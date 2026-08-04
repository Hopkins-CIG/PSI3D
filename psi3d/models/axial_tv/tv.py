import math
import torch

class AxialTV:
    """
    1D TV along z (batch axis B) for tensors (B, C, H, W).
    """

    def __init__(self, tv_z_iters: int = 30):
        self.tv_z_iters = tv_z_iters

    def tv_1d_z_direction(self, x: torch.Tensor, lambda_tv: float) -> torch.Tensor:

        if lambda_tv <= 0 or x.shape[0] <= 1:
            return x

        B, C, H, W = x.shape

        f = x.permute(1, 2, 3, 0).contiguous().view(C * H * W, B)

        with torch.no_grad():
            u = self._tv_1d_fgp_parallel_neumann(f, lambda_tv)

        u = u.view(C, H, W, B).permute(3, 0, 1, 2).contiguous()
        return u

    @staticmethod
    def _grad1d_last_neumann(u: torch.Tensor) -> torch.Tensor:

        g = torch.zeros_like(u)
        g[..., :-1] = u[..., 1:] - u[..., :-1]
        return g

    @staticmethod
    def _div1d_last_neumann(p: torch.Tensor) -> torch.Tensor:

        L = p.shape[-1]
        div = torch.zeros_like(p)
        if L == 1:
            div[..., 0] = -p[..., 0]
            return div
        div[..., 0] = -p[..., 0]
        div[..., 1:-1] = p[..., 0:-2] - p[..., 1:-1]
        div[..., -1] = p[..., -2]
        return div

    def _tv_1d_fgp_parallel_neumann(self, f: torch.Tensor, lam: float) -> torch.Tensor:

        N, L = f.shape
        if L <= 1:
            return f

        p = torch.zeros_like(f)
        p_old = torch.zeros_like(f)
        theta = 1.0

        tau = 1.0 / (4.0 * lam)

        for _ in range(self.tv_z_iters):

            u = f - lam * self._div1d_last_neumann(p)

            g = self._grad1d_last_neumann(u)

            p_new = p + tau * g
            p_new = torch.clamp(p_new, -1.0, 1.0)

            theta_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * theta * theta))
            p = p_new + ((theta - 1.0) / theta_new) * (p_new - p_old)

            p_old = p_new
            theta = theta_new

        u = f - lam * self._div1d_last_neumann(p)
        return u

    @torch.no_grad()
    def tv_1d_z_generator(
        self,
        x: torch.Tensor,
        rho: float,
    ) -> torch.Tensor:
        """
        GPnP-style generator around the exact proximal:
            x_gen = prox_{(rho^2) * TV_z}(x) + rho * N(0, I)  (eq 21)
        """
        x_prox = self.tv_1d_z_direction(x, lambda_tv=rho**2)
        return x_prox + rho * torch.randn_like(x)