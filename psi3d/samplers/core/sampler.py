import torch, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from .edm import EDMDenoiser
from psi3d.models.axial_tv import AxialTV

class PSI3DSampler:
    def __init__(self, config, model, vae, vae_type, operator, noiser, device):
        self.config = config
        self.model = model
        self.vae = vae
        self.vae_type = vae_type
        self.operator = operator
        self.noiser = noiser
        self.device = device
        self.tv_reg = AxialTV(tv_z_iters=getattr(config, 'tv_z_iters', 5))
        self.use_tv = 'off' if config.use_tv is False else config.use_tv

        if config.mode not in {'edm', 'edm_sde'}:
            raise NotImplementedError(f"Mode {self.config.mode} is not implemented.")
        mode = 'pfode' if config.mode == 'edm' else 'sde'
        self.edm = EDMDenoiser(model, device, **config.common_kwargs, **config.edm_kwargs, mode=mode)
    @property
    def display_name(self):
        return f'psi3d-{self.config.mode}-rho0={self.config.rho}-rhomin={self.config.rho_min}'

class PSI3DBatchSampler(PSI3DSampler):
    @property
    def display_name(self):
        return f'psi3d-batch-{self.config.mode}-rho0={self.config.rho}-rhomin={self.config.rho_min}'

    def __call__(self, gt, y_n, record=False, fname=None, save_root=None, inv_transform=None, metrics={}, slice_indices=None, slice_reconstruction_count=None):
        log = defaultdict(lambda: defaultdict(list))
        cmap = 'gray' if gt.shape[1] == 1 else None
        batch_size = gt.shape[0]
        x = torch.randn(batch_size, *gt.shape[1:]).to(gt.device)
        w = torch.randn(batch_size, *gt.shape[1:]).to(gt.device)
        print('x shape:', x.shape)
        print('gt shape:', gt.shape)

        x_save = inv_transform(x)
        z_save = torch.zeros_like(x_save)
        for name, metric in metrics.items():
            for b in range(batch_size):
                log[f'{b}'][name].append(metric(z_save[b].unsqueeze(0), inv_transform(gt[b].unsqueeze(0))).item())

        xs_save = torch.cat((inv_transform(gt), x_save), dim=-1)
        try:
            zs_save = torch.cat((inv_transform(y_n.reshape(*gt.shape)), z_save), dim=-1)
        except:
            try:
                zs_save = torch.cat((inv_transform(self.operator.A_pinv(y_n).reshape(*gt.shape)), z_save), dim=-1)
            except:
                zs_save = torch.cat((z_save, z_save), dim=-1)

        if record:
            for b in range(batch_size):
                log[f'{b}']["gt"] = inv_transform(gt[b:b+1, ...]).permute(0, 2, 3, 1).squeeze().cpu().numpy()
                log[f'{b}']["x"].append(x_save[b:b+1, ...].permute(0, 2, 3, 1).squeeze().cpu().numpy())

        samples = []
        best_psnrs = [-float('inf')] * batch_size
        best_samples = [None] * batch_size
        iters_count_as_sample = np.linspace(
            self.config.num_burn_in_iters,
            self.config.num_iters-1,
            self.config.num_samples_per_run+1,
            dtype=int
        )[1:]
        assert self.config.num_iters-1 in iters_count_as_sample, "num_iters-1 should be included in iters_count_as_sample"

        import time
        start_time = time.time()
        for i in range(self.config.num_iters):
            rho_iter = self.config.rho * (self.config.rho_decay_rate**i)
            rho_iter = max(rho_iter, self.config.rho_min)

            tv_rho_iter = self.config.tv_rho_start * (self.config.tv_rho_exp**i)
            tv_rho_iter = max(tv_rho_iter, self.config.tv_rho_min)

            if self.use_tv == 'off':
                w = torch.zeros_like(w).to(gt.device)
                z = self.operator.proximal_generator(x, y_n, self.noiser.sigma, rho_iter, add_noise=True)
            else:
                z = self.operator.proximal_generator_2priors(x, w, y_n, self.noiser.sigma, rho_iter, tv_rho_iter)

            z_min = z.view(z.shape[0], -1).min(dim=1, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1)
            z_max = z.view(z.shape[0], -1).max(dim=1, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1)
            z1 = 2 * (z - z_min) / (z_max - z_min) - 1

            with torch.no_grad():
                z_latent = self.vae.encode(z1)

            if self.vae_type == 'vqvae':
                z_latent = z_latent[0]
            elif self.vae_type == 'gumbel':

                z_latent = z_latent[0]
                z_latent = self.vae.post_quant_conv(z_latent)
            elif self.vae_type == 'klvae':

                z_latent = z_latent.mode()
            else:
                raise NotImplementedError(f"VAE type {self.vae_type} is not implemented.")

            l_rho = max(self.config.l_rho_start * self.config.l_rho_exp ** i, self.config.l_rho_min)

            x_latent = self.edm(z_latent, l_rho)

            x_latent = x_latent.float()
            with torch.no_grad():
                if self.vae_type == 'vqvae':
                    x = self.vae.decode(x_latent)
                elif self.vae_type == 'gumbel':
                    x = self.vae.decoder(x_latent)
                elif self.vae_type == 'klvae':
                    x = self.vae.decode(x_latent)
                else:
                    raise NotImplementedError(f"VAE type {self.vae_type} is not implemented.")

            print(f'x inverse transform min, max: [{inv_transform(x).min().item():.2f}, {inv_transform(x).max().item():.2f}]')

            if self.use_tv == 'deterministic':

                print('use_tv: deterministic')
                w = self.tv_reg.tv_1d_z_direction(z, lambda_tv=self.config.lambda_tv_z)

            elif self.use_tv == 'generator':

                print('use_tv: generator')
                w = self.tv_reg.tv_1d_z_generator(z, rho=tv_rho_iter)

            elif self.use_tv == 'off':
                print('use_tv: off')
            else:
                raise ValueError(f"Invalid use_tv value: {self.use_tv}")

            if i in iters_count_as_sample:
                samples.append(z)

            x_save = inv_transform(x)
            z_save = inv_transform(z)
            for name, metric in metrics.items():
                for b in range(batch_size):

                    log[f'{b}'][name].append(metric(z_save[b:b+1, ...], inv_transform(gt[b:b+1, ...])).item())
            gpu_mem = float(__import__('subprocess').check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits']).decode().strip()) / 1024
            print(f'Iter {i}/{self.config.num_iters}: PSI3D for batch of {batch_size} images | xrange: [{x.min().item():.2f}, {x.max().item():.2f}] | zrange: [{z.min().item():.2f}, {z.max().item():.2f}] | avg psnr: {sum(log[f"{b}"]["psnr"][-1] for b in range(batch_size)) / batch_size:.4f} | GPU: {gpu_mem:.1f}GB')

            for b in range(batch_size):
                current_psnr = log[f'{b}']["psnr"][-1]
                if current_psnr > best_psnrs[b]:
                    best_psnrs[b] = current_psnr

                    best_samples[b] = z[b:b+1, ...].clone()

            if i % (self.config.num_iters//10) == 0:
                xs_save = torch.cat((xs_save, x_save), dim=-1)
                zs_save = torch.cat((zs_save, z_save), dim=-1)

            if record:
                for b in range(batch_size):
                    log[f'{b}']["x"].append(x_save[b:b+1, ...].permute(0, 2, 3, 1).squeeze().cpu().numpy())

        elapsed_time = time.time() - start_time
        print(f'Completed {self.config.num_iters} iterations in {elapsed_time:.2f} seconds ({elapsed_time/self.config.num_iters:.3f}s per iteration)')

        def plot_metrics(b):
            import matplotlib.pyplot as plt_local
            matplotlib.use('Agg')
            fig, axes = plt_local.subplots(1, 3, figsize=(20, 5))

            axes[0].plot(log[f'{b}']["psnr"])
            psnr_max, psnr_last = np.amax(log[f'{b}']["psnr"]), log[f'{b}']["psnr"][-1]
            axes[0].set_title(f'psnr (max): {psnr_max:.4f}, (last): {psnr_last:.4f}')

            axes[1].plot(log[f'{b}']["ssim"])
            ssim_max, ssim_last = np.amax(log[f'{b}']["ssim"]), log[f'{b}']["ssim"][-1]
            axes[1].set_title(f'ssim (max): {ssim_max:.4f}, (last): {ssim_last:.4f}')

            axes[2].plot(log[f'{b}']["lpips"])
            lpips_min, lpips_last = np.amin(log[f'{b}']["lpips"]), log[f'{b}']["lpips"][-1]
            axes[2].set_title(f'lpips (min): {lpips_min:.4f}, (last): {lpips_last:.4f}')

            slice_idx = slice_indices[b] if slice_indices else b

            if slice_reconstruction_count is not None and slice_idx in slice_reconstruction_count:
                run_num = f"{slice_reconstruction_count[slice_idx] - 1:02d}"
            else:
                run_num = "00"
            fig.savefig(os.path.join(save_root, 'progress', f"{slice_idx:05d}_run_{run_num}_metrics.png"))
            plt_local.close(fig)
        with ThreadPoolExecutor(max_workers=16) as executor:
            executor.map(plot_metrics, range(batch_size))

        best_batch = torch.cat([best_samples[b] for b in range(batch_size) if best_samples[b] is not None], dim=0)
        if best_batch.shape[0] > 0:
            samples.append(best_batch)

        for b in range(batch_size):
            slice_samples = [inv_transform(samples[i][b:b+1, ...]) for i in range(len(samples))]
            samples_tensor = torch.stack(slice_samples, dim=0)
            mean_img = samples_tensor.mean(dim=0)
            std_img = samples_tensor.std(dim=0)
            error = torch.abs(mean_img - inv_transform(gt[b:b+1, ...]))
            within_3std = (error < 3 * std_img).float().mean().item() * 100
            print(f'Slice {b}: Percentage of pixels within 3 std range: {within_3std:.2f}%')
            for name, metric in metrics.items():
                print(f'Slice {b} {name} metric for mean image: {metric(mean_img, inv_transform(gt[b:b+1, ...])).item()}')

        def save_batch(b):
            xz_save = torch.cat((xs_save[b:b+1, ...], zs_save[b:b+1, ...]), dim=-2).permute(0, 2, 3, 1).squeeze().cpu().numpy()

            slice_idx = slice_indices[b] if slice_indices else b

            if slice_reconstruction_count is not None and slice_idx in slice_reconstruction_count:
                run_num = f"{slice_reconstruction_count[slice_idx] - 1:02d}"
            else:
                run_num = "00"
            Image.fromarray((xz_save * 255).astype(np.uint8), mode='L').save(os.path.join(save_root, 'progress', f"{slice_idx:05d}_run_{run_num}_x_and_z.png"))
            np.save(os.path.join(save_root, 'progress', f"{slice_idx:05d}_run_{run_num}_log.npy"), log[f'{b}'])
        with ThreadPoolExecutor(max_workers=8) as executor:
            executor.map(save_batch, range(batch_size))

        return torch.stack(samples, dim=1)