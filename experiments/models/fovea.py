import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def stratified_offsets(
    batch_size: int,
    num_saccades: int,
    num_samples: int,
    device: torch.device,
    dtype: torch.dtype,
    jitter: float = 0.85,
) -> torch.Tensor:
    """
    Generate stratified (jittered grid) 2D offsets in [-1, 1]^2 per fixation.
    Returns shape (B, K, N, 2), where N is a square number (or rounded grid).
    """
    side = max(1, int(math.isqrt(num_samples)))
    n_grid = side * side

    lin = torch.linspace(-1.0 + 1.0 / side, 1.0 - 1.0 / side, side, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    base = torch.stack([gx, gy], dim=-1).reshape(1, 1, n_grid, 2)  # (1, 1, n_grid, 2)

    cell_half = 1.0 / side
    noise = (torch.rand(batch_size, num_saccades, n_grid, 2, device=device, dtype=dtype) * 2.0 - 1.0)
    offsets = (base + jitter * cell_half * noise).clamp(-1.0, 1.0)

    # If num_samples isn't a perfect square, pad with random points in [-1, 1]^2
    if num_samples > n_grid:
        extra = torch.rand(batch_size, num_saccades, num_samples - n_grid, 2, device=device, dtype=dtype) * 2.0 - 1.0
        offsets = torch.cat([offsets, extra], dim=2)
    elif num_samples < n_grid:
        offsets = offsets[:, :, :num_samples, :]

    return offsets


class FovealMCConvEncoder(nn.Module):
    """
    Continuous radial coordinate warp + stratified Monte Carlo convolution
    around fixation centers c in [-1, 1]^2.

    Input image x: (B, C_in, H, W)
    Fixations centers: (B, K, 2) in [-1, 1] (x, y)
    Output tokens: (B, K, D_out)
    """

    def __init__(
        self,
        in_channels: int,
        out_dim: int,
        num_samples: int = 36,
        max_radius: float = 0.35,      # max visual half-span in normalized [-1, 1] coords
        warp_alpha: float = 3.0,       # higher alpha -> stronger foveal compression / wider periphery
        num_bases: int = 6,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.num_samples = num_samples
        self.max_radius = max_radius
        self.warp_alpha = warp_alpha
        self.num_bases = num_bases

        # Learnable kernel basis parameters (anisotropic 2D Gaussians / directional lobes)
        # Parameterized in warped offset space u_tilde in [-1, 1]^2
        self.basis_centers = nn.Parameter(torch.randn(num_bases, 2) * 0.35)
        self.basis_log_scales = nn.Parameter(torch.full((num_bases, 2), -0.5))
        self.basis_angles = nn.Parameter(torch.zeros(num_bases))
        self.basis_weights = nn.Parameter(torch.randn(num_bases) * 0.2)

        # Project aggregated MC features + fixation coordinates into token embedding
        feat_in = in_channels + 2  # sampled features + (dx, dy)
        self.proj = nn.Sequential(
            nn.Linear(feat_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.norm = nn.LayerNorm(out_dim)

    def warp_offsets(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Map raw uniform/stratified offsets u in [-1, 1]^2 through a smooth radial warp
        so inner values stay compact (high resolution) and outer values stretch outward.

        r_out = max_radius * (exp(alpha * r) - 1) / (exp(alpha) - 1)
        Returns:
          delta_xy: (B, K, N, 2) actual displacement in normalized [-1, 1] image space
          inv_density: (B, K, N, 1) approximate inverse sampling density weight (clamped)
        """
        eps = 1e-6
        r = torch.linalg.norm(u, dim=-1, keepdim=True).clamp(min=eps)  # (B, K, N, 1)
        theta = u / r  # unit direction (B, K, N, 2)

        denom = math.expm1(self.warp_alpha)
        r_warped = self.max_radius * torch.expm1(self.warp_alpha * r.clamp(max=1.0)) / denom

        # Derivative dr_warped / dr proportional to exp(alpha * r); 2D areal density scales ~ (dr/dr_warped) * (r/r_warped)
        radial_deriv = (self.max_radius * self.warp_alpha * torch.exp(self.warp_alpha * r.clamp(max=1.0))) / denom
        areal_scale = ((r_warped / r.clamp(min=eps)) * radial_deriv).clamp(min=0.05, max=20.0)

        # Normalize weight so mean weight across samples stays near 1.0
        inv_density = areal_scale / areal_scale.mean(dim=2, keepdim=True).clamp(min=1e-6)
        delta_xy = theta * r_warped
        return delta_xy, inv_density

    def eval_kernel(self, u: torch.Tensor) -> torch.Tensor:
        """
        Evaluate a multi-basis oriented kernel K(u) over u: (B, K, N, 2).
        Returns (B, K, N) scalar weights.
        """
        # Rotate u into each basis frame: (B, K, N, M, 2)
        cos_t = torch.cos(self.basis_angles)
        sin_t = torch.sin(self.basis_angles)

        # Shift by basis center: (B, K, N, 1, 2) - (1, 1, 1, M, 2)
        diff = u.unsqueeze(-2) - self.basis_centers.view(1, 1, 1, self.num_bases, 2)
        dx = diff[..., 0]
        dy = diff[..., 1]

        rx = cos_t * dx + sin_t * dy
        ry = -sin_t * dx + cos_t * dy

        scales = torch.exp(self.basis_log_scales).clamp(min=0.05, max=2.0)  # (M, 2)
        sx = scales[:, 0]
        sy = scales[:, 1]

        quad = -0.5 * ((rx / sx) ** 2 + (ry / sy) ** 2)
        # Soft-bounded basis responses
        responses = torch.exp(quad.clamp(min=-20.0))  # (B, K, N, M)
        k_val = (responses * self.basis_weights).sum(dim=-1)  # (B, K, N)
        return k_val

    def forward(self, x: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)
        centers: (B, K, 2) normalized coordinates in [-1, 1] (x, y)
        returns: (B, K, D_out)
        """
        B, C, H, W = x.shape
        _, K, _ = centers.shape

        u = stratified_offsets(B, K, self.num_samples, x.device, x.dtype)
        delta_xy, inv_density = self.warp_offsets(u)

        # Sample coordinates in [-1, 1]: (B, K, N, 2) -> grid_sample expects (B, H_out, W_out, 2)
        sample_coords = (centers.unsqueeze(2) + delta_xy).clamp(-1.0, 1.0)
        grid = sample_coords.view(B, K * self.num_samples, 1, 2)

        # F.grid_sample supports gradients w.r.t. both x and grid (bilinear interpolation)
        sampled = F.grid_sample(
            x,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )  # (B, C, K*N, 1)
        sampled = sampled.squeeze(-1).permute(0, 2, 1).contiguous()  # (B, K*N, C)
        sampled = sampled.view(B, K, self.num_samples, C)

        kernel_w = self.eval_kernel(u).unsqueeze(-1)  # (B, K, N, 1)
        weighted = sampled * kernel_w * inv_density  # (B, K, N, C)

        # Aggregate across N samples (mean estimator)
        pooled = weighted.mean(dim=2)  # (B, K, C)
        token_in = torch.cat([pooled, centers], dim=-1)  # (B, K, C + 2)
        return self.norm(self.proj(token_in))

class SpeechFovealAudioEncoder(nn.Module):
    """
    Continuous time-frequency coordinate warp + MC-Conv over a mel spectrogram.
    Mel spectrogram shape: (B, C, F_bins, T_frames)
    Focus centers: (B, K, 2) in [-1, 1] -> (t_center, f_center)
      where t in [-1, 1] maps across time, f in [-1, 1] maps across mel bins.
    Output tokens: (B, K, D_out)
    """

    def __init__(
        self,
        in_channels: int,
        out_dim: int,
        num_samples: int = 36,
        max_dt: float = 0.20,          # max half-span along time in normalized [-1, 1]
        max_df: float = 0.25,          # max half-span along mel-freq in normalized [-1, 1]
        warp_t: float = 2.0,           # temporal concentration around t_c
        warp_f: float = 2.5,           # spectral concentration around f_c
        num_bases: int = 6,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.num_samples = num_samples
        self.max_dt = max_dt
        self.max_df = max_df
        self.warp_t = warp_t
        self.warp_f = warp_f
        self.num_bases = num_bases

        # Oriented spectro-temporal basis functions in warped (u_t, u_f) space
        self.basis_centers = nn.Parameter(torch.randn(num_bases, 2) * 0.3)
        self.basis_log_scales = nn.Parameter(torch.full((num_bases, 2), -0.5))
        self.basis_angles = nn.Parameter(torch.zeros(num_bases))
        self.basis_weights = nn.Parameter(torch.randn(num_bases) * 0.2)

        # +2 for (t_center, f_center) coordinate grounding
        self.proj = nn.Sequential(
            nn.Linear(in_channels + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.norm = nn.LayerNorm(out_dim)

    def _stratified_2d(self, B: int, K: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        side = max(1, int(math.isqrt(self.num_samples)))
        n_grid = side * side
        lin = torch.linspace(-1.0 + 1.0 / side, 1.0 - 1.0 / side, side, device=device, dtype=dtype)
        gf, gt = torch.meshgrid(lin, lin, indexing="ij")
        base = torch.stack([gt, gf], dim=-1).reshape(1, 1, n_grid, 2)  # (u_t, u_f)

        cell_half = 1.0 / side
        jitter = (torch.rand(B, K, n_grid, 2, device=device, dtype=dtype) * 2.0 - 1.0) * (0.85 * cell_half)
        u = (base + jitter).clamp(-1.0, 1.0)

        if self.num_samples > n_grid:
            extra = torch.rand(B, K, self.num_samples - n_grid, 2, device=device, dtype=dtype) * 2.0 - 1.0
            u = torch.cat([u, extra], dim=2)
        elif self.num_samples < n_grid:
            u = u[:, :, : self.num_samples, :]
        return u

    def _warp_1d_axis(self, axis_u: torch.Tensor, max_span: float, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Smooth signed warp on [-1, 1] preserving sign and concentrating near 0.
        Returns (delta, inv_density_weight).
        """
        eps = 1e-6
        mag = axis_u.abs().clamp(min=eps, max=1.0)
        sign = torch.sign(axis_u)

        if alpha > 1e-4:
            denom = math.expm1(alpha)
            warped_mag = max_span * torch.expm1(alpha * mag) / denom
            deriv = (max_span * alpha * torch.exp(alpha * mag)) / denom
        else:
            warped_mag = max_span * mag
            deriv = torch.full_like(mag, max_span)

        inv_density = deriv.clamp(min=0.05, max=20.0)
        inv_density = inv_density / inv_density.mean(dim=2, keepdim=True).clamp(min=eps)
        return sign * warped_mag, inv_density

    def _eval_kernel(self, u: torch.Tensor) -> torch.Tensor:
        cos_a = torch.cos(self.basis_angles)
        sin_a = torch.sin(self.basis_angles)

        diff = u.unsqueeze(-2) - self.basis_centers.view(1, 1, 1, self.num_bases, 2)
        dt = diff[..., 0]
        df = diff[..., 1]

        rt = cos_a * dt + sin_a * df
        rf = -sin_a * dt + cos_a * df

        scales = torch.exp(self.basis_log_scales).clamp(min=0.05, max=2.0)
        quad = -0.5 * ((rt / scales[:, 0]) ** 2 + (rf / scales[:, 1]) ** 2)
        responses = torch.exp(quad.clamp(min=-20.0))
        return (responses * self.basis_weights).sum(dim=-1)  # (B, K, N)

    def forward(self, mel: torch.Tensor, centers_tf: torch.Tensor) -> torch.Tensor:
        """
        mel: (B, C, F_bins, T_frames)
        centers_tf: (B, K, 2) in [-1, 1] as (t_center, f_center)
        returns: (B, K, D_out)
        """
        B, C, _, _ = mel.shape
        _, K, _ = centers_tf.shape

        u = self._stratified_2d(B, K, mel.device, mel.dtype)  # (B, K, N, 2) -> (u_t, u_f)
        dt, w_t = self._warp_1d_axis(u[..., 0:1], self.max_dt, self.warp_t)
        df, w_f = self._warp_1d_axis(u[..., 1:2], self.max_df, self.warp_f)

        delta_tf = torch.cat([dt, df], dim=-1)  # (B, K, N, 2)
        inv_density = (w_t * w_f).clamp(min=0.05, max=25.0)
        inv_density = inv_density / inv_density.mean(dim=2, keepdim=True).clamp(min=1e-6)

        # F.grid_sample expects (x, y) where x = horizontal (time T) and y = vertical (freq F)
        sample_tf = (centers_tf.unsqueeze(2) + delta_tf).clamp(-1.0, 1.0)
        grid = sample_tf.view(B, K * self.num_samples, 1, 2)

        sampled = F.grid_sample(
            mel,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )  # (B, C, K*N, 1)
        sampled = sampled.squeeze(-1).permute(0, 2, 1).contiguous().view(B, K, self.num_samples, C)

        k_w = self._eval_kernel(u).unsqueeze(-1)  # (B, K, N, 1)
        pooled = (sampled * k_w * inv_density).mean(dim=2)  # (B, K, C)

        token_in = torch.cat([pooled, centers_tf], dim=-1)
        return self.norm(self.proj(token_in))
