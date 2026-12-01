"""GPU tile-wise phase-correlation alignment for a whole burst in one batched pass.

Each neighbor frame is split into overlapping tiles; per tile, normalized
cross-power spectrum (FFT) -> correlation surface -> peak = local displacement,
peak height = match confidence. Coarse-to-fine over tile sizes, then a single
grid_sample warp per neighbor. No per-frame Python loop, no learned weights.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PhaseAlign(nn.Module):
    def __init__(self, center_idx=2, levels=((64, 16), (32, 8), (16, 4)), lowpass=0.25):
        super().__init__()
        self.center_idx = center_idx
        self.levels = levels
        self.lowpass = lowpass
        for T, _ in levels:
            hann = torch.hann_window(T, periodic=False)
            self.register_buffer(f'win{T}', hann[:, None] * hann[None, :], persistent=False)
            fy = torch.fft.fftfreq(T)[:, None]
            fx = torch.fft.rfftfreq(T)[None, :]
            # attenuate high frequencies, which are dominated by sensor noise in LR thermal
            lp = torch.exp(-(fy ** 2 + fx ** 2) / (2 * lowpass ** 2))
            self.register_buffer(f'lp{T}', lp, persistent=False)

    @property
    def multiple(self):
        return max(S for _, S in self.levels)

    @staticmethod
    def _tiles(x, T, S):
        m, _, h, w = x.shape
        pad = (T - S) // 2
        xp = F.pad(x, (pad, pad, pad, pad), mode='reflect')
        u = F.unfold(xp, T, stride=S)
        return u.transpose(1, 2).reshape(m, h // S, w // S, T, T)

    def _phase_corr(self, ref, nbr, T, S):
        win = getattr(self, f'win{T}')
        rt = self._tiles(ref, T, S)
        nt = self._tiles(nbr, T, S)
        rt = (rt - rt.mean((-2, -1), keepdim=True)) * win
        nt = (nt - nt.mean((-2, -1), keepdim=True)) * win
        cross = torch.fft.rfft2(nt) * torch.fft.rfft2(rt).conj()
        mag = cross.abs()
        # flat tiles (saturated / blank regions) have zero spectrum -> zero confidence, not NaN
        cross = cross / (mag + 1e-3 * mag.amax((-2, -1), keepdim=True) + 1e-8) * getattr(self, f'lp{T}')
        r = torch.fft.fftshift(torch.fft.irfft2(cross, s=(T, T)), dim=(-2, -1))
        # scale so a perfect match peaks at ~1 (lowpass weighting shrinks the delta)
        r = r * (T * T) / (2 * getattr(self, f'lp{T}').sum())

        m, hl, wl = r.shape[:3]
        flat = r.reshape(m, hl, wl, T * T)
        peak, idx = flat.max(-1)
        py = (idx // T).clamp(1, T - 2)
        px = (idx % T).clamp(1, T - 2)

        def at(dy, dx):
            return flat.gather(-1, ((py + dy) * T + (px + dx)).unsqueeze(-1)).squeeze(-1)

        # lowpass makes the peak ~Gaussian, so a 3-point Gaussian (log-parabola) fit is near-unbiased
        c, l, rr, u, d = [v.clamp_min(1e-4).log() for v in
                          (at(0, 0), at(0, -1), at(0, 1), at(-1, 0), at(1, 0))]
        sub_x = ((l - rr) / (2 * (l - 2 * c + rr)).clamp(max=-1e-6)).clamp(-0.5, 0.5)
        sub_y = ((u - d) / (2 * (u - 2 * c + d)).clamp(max=-1e-6)).clamp(-0.5, 0.5)
        flow = torch.stack([px - T // 2 + sub_x, py - T // 2 + sub_y], dim=1).float()
        conf = peak.unsqueeze(1)
        # confidence-weighted 3x3 smoothing on the tile grid suppresses isolated bad peaks
        wsum = F.avg_pool2d(conf, 3, 1, 1, count_include_pad=False)
        flow = F.avg_pool2d(flow * conf, 3, 1, 1, count_include_pad=False) / wsum.clamp_min(1e-6)
        return flow, conf

    @staticmethod
    def _warp(x, flow):
        m, _, h, w = x.shape
        gy, gx = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype),
                                torch.arange(w, device=x.device, dtype=x.dtype), indexing='ij')
        sx = (2 * (gx + flow[:, 0]) + 1) / w - 1
        sy = (2 * (gy + flow[:, 1]) + 1) / h - 1
        return F.grid_sample(x, torch.stack([sx, sy], -1), mode='bilinear',
                             padding_mode='border', align_corners=False)

    def forward(self, burst):
        """burst: (B, N, H, W) -> warped (B, N, H, W), conf (B, N, H, W), flow (B, N, 2, H, W).
        H and W must be multiples of self.multiple."""
        b, n, h, w = burst.shape
        burst = burst.float()
        c = self.center_idx
        nbr_idx = [i for i in range(n) if i != c]
        nbr = burst[:, nbr_idx].reshape(b * (n - 1), 1, h, w)
        ref = burst[:, c:c + 1].expand(b, n - 1, h, w).reshape(b * (n - 1), 1, h, w)

        flow = torch.zeros(b * (n - 1), 2, h, w, device=burst.device)
        conf = None
        cur = nbr
        for T, S in self.levels:
            f, cf = self._phase_corr(ref, cur, T, S)
            flow = flow + F.interpolate(f, size=(h, w), mode='bilinear', align_corners=False)
            conf = F.interpolate(cf, size=(h, w), mode='bilinear', align_corners=False)
            cur = self._warp(nbr, flow)

        warped = burst.clone()
        warped[:, nbr_idx] = cur.reshape(b, n - 1, h, w)
        conf_all = torch.ones_like(burst)
        conf_all[:, nbr_idx] = conf.reshape(b, n - 1, h, w).clamp(0, 1)
        flow_all = torch.zeros(b, n, 2, h, w, device=burst.device)
        flow_all[:, nbr_idx] = flow.reshape(b, n - 1, 2, h, w)
        return warped, conf_all, flow_all
