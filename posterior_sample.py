import torch, os, hydra, logging
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from torchvision import transforms
from psi3d.data import get_dataset, get_dataloader
from psi3d.utils.sliding_window import calculate_sliding_window_indexes
from psi3d.utils.set_cover import calculate_set_cover_indexes
from psi3d.tasks import get_operator, get_noise
from psi3d.models import get_model
from psi3d.samplers import get_sampler
from monai.metrics import PSNRMetric, SSIMMetric
from taming.modules.losses.lpips import LPIPS

@hydra.main(version_base="1.2", config_path="configs", config_name="default")
def posterior_sample(cfg):

    which_list = getattr(cfg.data, 'which_list', None)
    if which_list is not None:
        volume_ids = which_list
    else:
        volume_ids = [cfg.data.which]

    device_str = f"cuda:{cfg.gpu}" if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)
    model = get_model(**cfg.model).to(device).eval()
    vae = get_model(**cfg.vae).to(device).eval()

    all_volume_metrics = []
    best_psnr = -float('inf')
    best_volume_id = None

    for vol_idx, volume_id in enumerate(volume_ids):
        print(f"\n{'='*80}")
        print(f"Processing Volume {volume_id} ({vol_idx+1}/{len(volume_ids)})")
        print(f"{'='*80}\n")

        cfg.data.which = volume_id

        metrics_dict = _process_single_volume(cfg, model, vae)
        all_volume_metrics.append(metrics_dict)

        np.save(os.path.join(metrics_dict['out_path'], 'volume_gt.npy'), metrics_dict['gt_volume_norm'])
        np.save(os.path.join(metrics_dict['out_path'], 'volume_recon_last.npy'), metrics_dict['recon_volume_last_norm'])
        np.save(os.path.join(metrics_dict['out_path'], 'volume_recon_mean.npy'), metrics_dict['recon_volume_mean_norm'])

        if 'recon_volumes_all_norm' in metrics_dict:
            for sample_idx, vol in enumerate(metrics_dict['recon_volumes_all_norm']):
                np.save(os.path.join(metrics_dict['out_path'], f'volume_recon_sample{sample_idx+1}.npy'), vol)

        if metrics_dict['psnr'] > best_psnr:
            best_psnr = metrics_dict['psnr']
            best_volume_id = volume_id
            print(f"✓ New best volume: ID={volume_id}, PSNR={best_psnr:.4f} dB (last sample)")

    if len(volume_ids) > 1:
        _save_aggregate_stats(cfg, all_volume_metrics, best_psnr, best_volume_id)

def _process_single_volume(cfg, model, vae):

    data_config = cfg.data
    task_config = cfg.task
    sampler_config = cfg.sampler
    tv_config = cfg.tv

    import omegaconf
    sampler_dict = omegaconf.OmegaConf.to_container(sampler_config, resolve=True)
    tv_dict = omegaconf.OmegaConf.to_container(tv_config, resolve=True)
    merged_dict = {**sampler_dict, **tv_dict}
    sampler_config = omegaconf.OmegaConf.create(merged_dict)

    device_str = f"cuda:{cfg.gpu}" if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)

    operator = get_operator(**task_config.operator, device=device)
    noiser = get_noise(**task_config.noise)

    transform = transforms.Compose([
        transforms.Normalize((0.5), (0.5))
    ])
    inv_transform = transforms.Compose([
        transforms.Normalize((-1), (2)),
        transforms.Lambda(lambda x: x.clamp(0, 1).detach())
    ])

    sliding_window_indices = None
    if hasattr(cfg, 'set_cover') and cfg.set_cover.enabled:
        print("Setting up stochastic set cover reconstruction")
        sliding_window_indices = calculate_set_cover_indexes(
            batch_size=cfg.set_cover.batch_size,
            total_slices=cfg.set_cover.total_slices,
            num_batches=cfg.set_cover.num_batches,
            min_coverage=cfg.set_cover.min_coverage,
            seed=cfg.set_cover.seed
        )
        print(f"DEBUG: Generated {len(sliding_window_indices)} set cover batches")
        for i, (start, end) in enumerate(sliding_window_indices):
            num_slices = end - start + 1
            print(f"DEBUG: Batch {i}: {start}-{end} ({num_slices} slices)")
    elif hasattr(cfg, 'sliding_window') and cfg.sliding_window.enabled:
        print("Setting up sliding window reconstruction")
        sliding_window_indices = calculate_sliding_window_indexes(
            batch_size=cfg.sliding_window.batch_size,
            total_slices=cfg.sliding_window.total_slices,
            num_batches=cfg.sliding_window.num_batches
        )
        print(f"DEBUG: Generated {len(sliding_window_indices)} sliding window batches")
        for i, (start, end) in enumerate(sliding_window_indices):
            num_slices = end - start + 1
            print(f"DEBUG: Batch {i}: {start}-{end} ({num_slices} slices)")

    data_config_filtered = {k: v for k, v in data_config.items() if k != 'which_list'}
    dataset = get_dataset(**data_config_filtered, transform=transform, sliding_window_indices=sliding_window_indices)
    num_test_images = len(dataset)
    try:

        bs = cfg.sampler.batch_size
    except:

        bs = 1

    use_batching = (hasattr(cfg, 'set_cover') and cfg.set_cover.enabled) or\
                   (hasattr(cfg, 'sliding_window') and cfg.sliding_window.enabled)
    if use_batching:

        num_batches = len(sliding_window_indices)
        dataloader = None
        dataloader_iter = None

        slice_reconstruction_count = {}
    else:

        dataloader = get_dataloader(dataset, batch_size=bs, num_workers=0, train=False)
        dataloader_iter = iter(dataloader)
        num_batches = len(dataloader)
        slice_reconstruction_count = None

    sampler = get_sampler(sampler_config, model=model, vae=vae, vae_type=cfg.vae.name, operator=operator, noiser=noiser, device=device)

    exp_name = '_'.join([dataset.display_name, operator.display_name, noiser.display_name, sampler.display_name])
    exp_name += '' if len(cfg.add_exp_name) == 0 else '_' + cfg.add_exp_name
    logger = logging.getLogger(exp_name)
    out_path = os.path.join(getattr(cfg, "results_dir", "results"), exp_name)
    os.makedirs(out_path, exist_ok=True)
    for img_dir in ['gt', 'meas', 'recon', 'progress']:
        os.makedirs(os.path.join(out_path, img_dir), exist_ok=True)

    meta_log = defaultdict(lambda: defaultdict(list))
    meta_log["statistics_based_on_one_sample"] = defaultdict(lambda: defaultdict(list))
    meta_log["statistics_based_on_mean"] = defaultdict(lambda: defaultdict(list))
    metrics = {
        'psnr': PSNRMetric(max_val=1),
        'ssim': SSIMMetric(spatial_dims=2),
        'lpips': LPIPS().to(device).eval(),
    }

    gt_volume_slices = {}
    recon_volume_slices_last = defaultdict(list)
    recon_volume_slices_mean = defaultdict(list)
    recon_volume_slices_all = defaultdict(lambda: defaultdict(list))
    save_all_samples = getattr(cfg, 'save_all_sample_volumes', False)

    for i in range(num_batches):
        if use_batching:

            mode = "set cover" if (hasattr(cfg, 'set_cover') and cfg.set_cover.enabled) else "sliding window"
            print(f"DEBUG: Processing {mode} batch {i}/{num_batches}")
            ref_img = dataset.get_sliding_window_batch(i)
        else:

            print(f"DEBUG: Processing normal batch {i}/{num_batches}")
            ref_img = next(dataloader_iter)
        logger.info(f"Inference for batch {i} on device {device_str}")
        file_idx = f"{i:05d}"
        ref_img = ref_img.to(device)
        cmap = 'gray' if ref_img.shape[1] == 1 else None
        print(f"DEBUG: Batch {i} final shape: {ref_img.shape}")

        current_bs = ref_img.shape[0]

        if use_batching:
            start_idx, end_idx = sliding_window_indices[i]
            slice_indices = list(range(start_idx, end_idx + 1))
        else:
            start_idx = i * bs
            slice_indices = list(range(start_idx, min(start_idx + bs, len(dataset))))
        print(f"DEBUG: Batch {i} slice indices: {slice_indices}")

        y_n = operator.forward(ref_img)

        log = defaultdict(lambda: defaultdict(list))
        for b in range(current_bs):
            log[f'{b}']["consistency_gt"] = torch.norm(operator.forward(ref_img[b:b+1, ...]) - y_n[b:b+1, ...]).item()
            log[f'{b}']["gt"] = inv_transform(ref_img[b:b+1, ...]).permute(0, 2, 3, 1).squeeze().cpu().numpy()

            slice_idx = slice_indices[b]
            plt.imsave(os.path.join(out_path, 'gt', f"{slice_idx:05d}.png"), log[f'{b}']["gt"], cmap=cmap)

            try:
                log[f'{b}']["meas"] = inv_transform(y_n[b:b+1, ...].reshape(*ref_img[b:b+1, ...].shape)).permute(0, 2, 3, 1).squeeze().cpu().numpy()
                plt.imsave(os.path.join(out_path, 'meas', f"{slice_idx:05d}.png"), log[f'{b}']["meas"], cmap=cmap)
                if hasattr(operator, 'kernel'):
                    plt.imsave(os.path.join(out_path, 'meas', f"{slice_idx:05d}_kernel.png"), operator.kernel.detach().cpu())
            except:
                try:

                    log[f'{b}']["meas"] = inv_transform(y_n[b:b+1, ...]).permute(0, 2, 3, 1).squeeze().cpu().numpy()
                    plt.imsave(os.path.join(out_path, 'meas', f"{slice_idx:05d}.png"), log[f'{b}']["meas"], cmap=cmap)
                except:

                    log[f'{b}']["meas"] = inv_transform(operator.A_pinv(y_n[b:b+1, ...]).reshape(*ref_img[b:b+1, ...].shape)).permute(0, 2, 3, 1).squeeze().cpu().numpy()
                    plt.imsave(os.path.join(out_path, 'meas', f"{slice_idx:05d}_pinv.png"), log[f'{b}']["meas"], cmap=cmap)

        if slice_reconstruction_count is not None:
            for slice_idx in slice_indices:
                if slice_idx not in slice_reconstruction_count:
                    slice_reconstruction_count[slice_idx] = 0
                slice_reconstruction_count[slice_idx] += 1

        batch_samples = sampler(
            gt=ref_img,
            y_n=y_n,
            record=cfg.record,
            fname=file_idx,
            save_root=out_path,
            inv_transform=inv_transform,
            metrics=metrics,
            slice_indices=slice_indices,
            slice_reconstruction_count=slice_reconstruction_count
        )
        batch_samples = inv_transform(batch_samples)
        if batch_samples.dim() == 4:
            batch_samples = batch_samples.unsqueeze(0)
        print(f"Batch samples shape: {batch_samples.shape}")

        for b in range(current_bs):
            slice_idx = slice_indices[b]
            img_min, img_max = dataset.norm_params[slice_idx]
            print(f"DEBUG: Slice {slice_idx} min, max: {img_min}, {img_max}")
            batch_samples[b] = batch_samples[b] * (img_max - img_min) + img_min

        for b in range(current_bs):
            slice_idx = slice_indices[b]
            samples = batch_samples[b]
            sample_last = samples[[-1]]
            sample_mean = torch.mean(samples, dim=0, keepdim=True)
            print(f"DEBUG: Slice {slice_idx} recon after denorm min, max: {sample_last.min().item()}, {sample_last.max().item()}")

            img_min, img_max = dataset.norm_params[slice_idx]
            gt_denorm = inv_transform(ref_img[b:b+1, ...]).squeeze().cpu().numpy()
            gt_denorm = gt_denorm * (img_max - img_min) + img_min

            gt_volume_slices[slice_idx] = gt_denorm
            recon_volume_slices_last[slice_idx].append(sample_last.squeeze().cpu().numpy())
            recon_volume_slices_mean[slice_idx].append(sample_mean.squeeze().cpu().numpy())

            if save_all_samples:
                for sample_idx in range(len(samples)):
                    recon_volume_slices_all[sample_idx][slice_idx].append(samples[sample_idx].squeeze().cpu().numpy())

            if len(samples) > 1:
                mean, std = torch.mean(samples, dim=0, keepdim=True), torch.std(samples, dim=0, keepdim=True)

            log[f'{b}']["samples"].append(sample_last.permute(0, 2, 3, 1).squeeze().cpu().numpy())
            for name, metric in metrics.items():
                log[f'{b}'][name+"_sample"].append(metric(sample_last, inv_transform(ref_img[b:b+1, ...])).item())
            log[f'{b}']["consistency_sample"].append(torch.norm(operator.forward(transform(sample_last)) - y_n[b:b+1, ...]).item())
            if len(samples) > 1:
                log[f'{b}']["means"].append(mean.permute(0, 2, 3, 1).squeeze().cpu().numpy())
                log[f'{b}']["stds"].append(std.permute(0, 2, 3, 1).squeeze().cpu().numpy())
                for name, metric in metrics.items():
                    log[f'{b}'][name+"_mean"].append(metric(mean, inv_transform(ref_img[b:b+1, ...])).item())
                log[f'{b}']["consistency_mean"].append(torch.norm(operator.forward(transform(mean)) - y_n[b:b+1, ...]).item())

        def save_recon_images(b):
            slice_idx = slice_indices[b]
            run_idx = (slice_reconstruction_count[slice_idx] - 1) if slice_reconstruction_count is not None else 0
            run_idx_str = f"{run_idx:02d}"
            sample_img = (log[f'{b}']["samples"][-1] * 255).astype(np.uint8)
            Image.fromarray(sample_img, mode='L').save(os.path.join(out_path, 'recon', f"{slice_idx:05d}_run_{run_idx_str}_sample.png"))
            if len(log[f'{b}']["means"]) > 0:
                mean_img = (log[f'{b}']["means"][-1] * 255).astype(np.uint8)
                std_img = (log[f'{b}']["stds"][-1] * 255).astype(np.uint8)
                Image.fromarray(mean_img, mode='L').save(os.path.join(out_path, 'recon', f"{slice_idx:05d}_run_{run_idx_str}_mean.png"))
                Image.fromarray(std_img, mode='L').save(os.path.join(out_path, 'recon', f"{slice_idx:05d}_run_{run_idx_str}_std.png"))
        with ThreadPoolExecutor(max_workers=8) as executor:
            executor.map(save_recon_images, range(current_bs))

        for b in range(current_bs):
            slice_idx = slice_indices[b]
            run_idx = (slice_reconstruction_count[slice_idx] - 1) if slice_reconstruction_count is not None else 0
            run_idx_str = f"{run_idx:02d}"
            np.save(os.path.join(out_path, 'recon', f"{slice_idx:05d}_run_{run_idx_str}_log.npy"), log[f'{b}'])

            with open(os.path.join(out_path, 'recon', f"{slice_idx:05d}_run_{run_idx_str}_metrics.txt"), "w") as f:
                f.write('Statistics for this reconstruction (single run):\n')
                f.write('\n')
                for name, _ in metrics.items():
                    s = np.mean(log[f'{b}'][name+"_sample"])
                    f.write(f'{name}: {s}\n')
                s = np.mean(log[f'{b}']["consistency_sample"])
                f.write(f'consistency_sample: {s}\n')
                if len(samples) > 1:
                    f.write('\n')
                    f.write('='*70+'\n')
                    f.write('\n')
                    f.write(f'Statistics based on the mean over {len(samples)} samples in this run:\n')
                    f.write('\n')
                    for name, _ in metrics.items():
                        s = np.mean(log[f'{b}'][name+"_mean"])
                        f.write(f'{name} (mean over samples): {s}\n')
                    s = np.mean(log[f'{b}']["consistency_mean"])
                    f.write(f'consistency_mean: {s}\n')
                f.write('\n')
                f.write('='*70+'\n')
                f.write('\n')
                f.write(f'consistency (gt): {log[f"{b}"]["consistency_gt"]}\n')
                f.close()

    slice_indices_sorted = sorted(gt_volume_slices.keys())
    gt_volume = np.stack([gt_volume_slices[idx] for idx in slice_indices_sorted], axis=0)
    recon_volume_last = np.stack([np.mean(recon_volume_slices_last[idx], axis=0) for idx in slice_indices_sorted], axis=0)
    recon_volume_mean = np.stack([np.mean(recon_volume_slices_mean[idx], axis=0) for idx in slice_indices_sorted], axis=0)

    if save_all_samples:
        num_samples = len(recon_volume_slices_all)
        recon_volumes_all = []
        for sample_idx in range(num_samples):
            vol = np.stack([np.mean(recon_volume_slices_all[sample_idx][idx], axis=0) for idx in slice_indices_sorted], axis=0)
            recon_volumes_all.append(vol)

    print(f"GT volume before norm: shape={gt_volume.shape}, range=[{gt_volume.min():.6f}, {gt_volume.max():.6f}]")
    print(f"Recon volume (last) before norm: shape={recon_volume_last.shape}, range=[{recon_volume_last.min():.6f}, {recon_volume_last.max():.6f}]")
    print(f"Recon volume (mean) before norm: shape={recon_volume_mean.shape}, range=[{recon_volume_mean.min():.6f}, {recon_volume_mean.max():.6f}]")

    gt_min, gt_max = gt_volume.min(), gt_volume.max()
    gt_volume_norm = (gt_volume - gt_min) / (gt_max - gt_min)
    recon_volume_last_norm = (recon_volume_last - gt_min) / (gt_max - gt_min)
    recon_volume_mean_norm = (recon_volume_mean - gt_min) / (gt_max - gt_min)

    recon_volumes_all_norm = []
    if save_all_samples:
        for vol in recon_volumes_all:
            recon_volumes_all_norm.append(((vol - gt_min) / (gt_max - gt_min)).astype(np.float16))

    from monai.metrics import MultiScaleSSIMMetric
    gt_vol = torch.from_numpy(gt_volume_norm).unsqueeze(0).unsqueeze(0).float().to(device)
    recon_vol_last = torch.from_numpy(recon_volume_last_norm).unsqueeze(0).unsqueeze(0).float().to(device)
    recon_vol_mean = torch.from_numpy(recon_volume_mean_norm).unsqueeze(0).unsqueeze(0).float().to(device)

    psnr_3d_last = PSNRMetric(max_val=1.0)(recon_vol_last, gt_vol).item()
    ssim_3d_last = SSIMMetric(spatial_dims=3)(recon_vol_last, gt_vol).item()
    ms_ssim_3d_last = MultiScaleSSIMMetric(spatial_dims=3, data_range=1.0, kernel_size=7,
                                           weights=[0.0448, 0.2856, 0.3001, 0.2363, 0.1333])(recon_vol_last, gt_vol).item()
    lpips_net = LPIPS().to(device).eval()
    lpips_vals_last = [lpips_net(recon_vol_last[0, :, i:i+1].repeat(1, 3, 1, 1),
                                  gt_vol[0, :, i:i+1].repeat(1, 3, 1, 1)).item()
                       for i in range(gt_vol.shape[2])]
    lpips_avg_last = np.mean(lpips_vals_last)

    psnr_3d_mean = PSNRMetric(max_val=1.0)(recon_vol_mean, gt_vol).item()
    ssim_3d_mean = SSIMMetric(spatial_dims=3)(recon_vol_mean, gt_vol).item()
    ms_ssim_3d_mean = MultiScaleSSIMMetric(spatial_dims=3, data_range=1.0, kernel_size=7,
                                           weights=[0.0448, 0.2856, 0.3001, 0.2363, 0.1333])(recon_vol_mean, gt_vol).item()
    lpips_vals_mean = [lpips_net(recon_vol_mean[0, :, i:i+1].repeat(1, 3, 1, 1),
                                  gt_vol[0, :, i:i+1].repeat(1, 3, 1, 1)).item()
                       for i in range(gt_vol.shape[2])]
    lpips_avg_mean = np.mean(lpips_vals_mean)

    print(f"\n3D Volume Metrics (Last Sample):")
    print(f"  PSNR: {psnr_3d_last:.4f} dB | SSIM: {ssim_3d_last:.4f} | MS-SSIM: {ms_ssim_3d_last:.4f} | LPIPS: {lpips_avg_last:.4f}")
    print(f"3D Volume Metrics (Mean Sample):")
    print(f"  PSNR: {psnr_3d_mean:.4f} dB | SSIM: {ssim_3d_mean:.4f} | MS-SSIM: {ms_ssim_3d_mean:.4f} | LPIPS: {lpips_avg_mean:.4f}")

    with open(os.path.join(out_path, 'volume_metrics.txt'), "w") as f:
        f.write(f"Volume ID: {cfg.data.which}\n")
        f.write(f"\nLast Sample:\n")
        f.write(f"PSNR: {psnr_3d_last:.4f} dB\n")
        f.write(f"SSIM: {ssim_3d_last:.4f}\n")
        f.write(f"MS-SSIM: {ms_ssim_3d_last:.4f}\n")
        f.write(f"LPIPS: {lpips_avg_last:.4f}\n")
        f.write(f"\nMean Sample:\n")
        f.write(f"PSNR: {psnr_3d_mean:.4f} dB\n")
        f.write(f"SSIM: {ssim_3d_mean:.4f}\n")
        f.write(f"MS-SSIM: {ms_ssim_3d_mean:.4f}\n")
        f.write(f"LPIPS: {lpips_avg_mean:.4f}\n")

    logger.info(f"Finished inference")

    result = {
        'volume_id': cfg.data.which,
        'psnr': psnr_3d_last,
        'ssim': ssim_3d_last,
        'ms_ssim': ms_ssim_3d_last,
        'lpips': lpips_avg_last,
        'psnr_mean': psnr_3d_mean,
        'ssim_mean': ssim_3d_mean,
        'ms_ssim_mean': ms_ssim_3d_mean,
        'lpips_mean': lpips_avg_mean,
        'gt_volume_norm': gt_volume_norm.astype(np.float16),
        'recon_volume_last_norm': recon_volume_last_norm.astype(np.float16),
        'recon_volume_mean_norm': recon_volume_mean_norm.astype(np.float16),
        'out_path': out_path
    }
    if save_all_samples:
        result['recon_volumes_all_norm'] = recon_volumes_all_norm
    return result

def _save_aggregate_stats(cfg, all_metrics, best_psnr, best_volume_id):
    """Save aggregate statistics across all volumes."""

    avg_psnr = np.mean([m['psnr'] for m in all_metrics])
    avg_ssim = np.mean([m['ssim'] for m in all_metrics])
    avg_ms_ssim = np.mean([m['ms_ssim'] for m in all_metrics])
    avg_lpips = np.mean([m['lpips'] for m in all_metrics])

    avg_psnr_mean = np.mean([m['psnr_mean'] for m in all_metrics])
    avg_ssim_mean = np.mean([m['ssim_mean'] for m in all_metrics])
    avg_ms_ssim_mean = np.mean([m['ms_ssim_mean'] for m in all_metrics])
    avg_lpips_mean = np.mean([m['lpips_mean'] for m in all_metrics])

    for metrics in all_metrics:
        vol_metrics_path = os.path.join(metrics['out_path'], 'volume_metrics.txt')
        with open(vol_metrics_path, "a") as f:
            f.write(f"\n{'='*70}\n")
            f.write(f"Aggregate statistics across {len(all_metrics)} volumes:\n")
            f.write(f"\nLast Sample:\n")
            f.write(f"Average PSNR: {avg_psnr:.4f} dB\n")
            f.write(f"Average SSIM: {avg_ssim:.4f}\n")
            f.write(f"Average MS-SSIM: {avg_ms_ssim:.4f}\n")
            f.write(f"Average LPIPS: {avg_lpips:.4f}\n")
            f.write(f"\nMean Sample:\n")
            f.write(f"Average PSNR: {avg_psnr_mean:.4f} dB\n")
            f.write(f"Average SSIM: {avg_ssim_mean:.4f}\n")
            f.write(f"Average MS-SSIM: {avg_ms_ssim_mean:.4f}\n")
            f.write(f"Average LPIPS: {avg_lpips_mean:.4f}\n")
            f.write(f"\nBest volume: ID={best_volume_id}, PSNR={best_psnr:.4f} dB (last sample)\n")

    print(f"\n{'='*80}")
    print(f"Aggregate Statistics ({len(all_metrics)} volumes):")
    print(f"  Last Sample - Avg PSNR: {avg_psnr:.4f} dB, SSIM: {avg_ssim:.4f}, MS-SSIM: {avg_ms_ssim:.4f}, LPIPS: {avg_lpips:.4f}")
    print(f"  Mean Sample - Avg PSNR: {avg_psnr_mean:.4f} dB, SSIM: {avg_ssim_mean:.4f}, MS-SSIM: {avg_ms_ssim_mean:.4f}, LPIPS: {avg_lpips_mean:.4f}")
    print(f"  Best Volume: ID={best_volume_id} (PSNR={best_psnr:.4f} dB, last sample)")
    print(f"{'='*80}\n")

if __name__ == '__main__':
    posterior_sample()