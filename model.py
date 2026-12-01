"""PAFuNet (Phase-Aligned Fusion Network): x4 burst super-resolution for thermal video.

raw (unaligned) LR burst, 9 frames
  -> PhaseAlign: batched tile phase correlation, coarse-to-fine (GPU, no learned weights)
       => warped frames + per-pixel match confidence (correlation peak height)
  -> shared per-frame stem on [warped, confidence], one batched call over B*N frames
  -> channel fusion (1x1) -> residual conv body at LR resolution
  -> two-step pixel-shuffle x4 head, + bicubic upsample of the center frame

The confidence channel lets the network discount regions where phase correlation
failed (low texture, occlusion, parallax) instead of trusting the warp. No optical-flow
network and no deformable convolution: alignment is FFT-based, so the network stays
real-time.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase_align import PhaseAlign


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, 1, 1)
        self.conv2 = nn.Conv2d(c, c, 3, 1, 1)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return x + self.conv2(self.act(self.conv1(x)))


class PAFuNet(nn.Module):
    def __init__(self, n_frames=9, stem_feat=48, num_feat=96, num_blocks=24):
        super().__init__()
        self.n_frames = n_frames
        self.center_idx = n_frames // 2
        self.align = PhaseAlign(center_idx=self.center_idx)
        act = nn.LeakyReLU(0.1, inplace=True)
        self.stem = nn.Sequential(nn.Conv2d(2, stem_feat, 3, 1, 1), act,
                                  nn.Conv2d(stem_feat, stem_feat, 3, 1, 1), act)
        self.fuse = nn.Conv2d(n_frames * stem_feat, num_feat, 1)
        self.body = nn.Sequential(*[ResBlock(num_feat) for _ in range(num_blocks)])
        self.body_tail = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.head = nn.Sequential(
            nn.Conv2d(num_feat, 32 * 4, 3, 1, 1), nn.PixelShuffle(2), act,
            nn.Conv2d(32, 16 * 4, 3, 1, 1), nn.PixelShuffle(2), act,
            nn.Conv2d(16, 1, 3, 1, 1))
        self.act = act

    def forward(self, burst):
        """burst: (B, N, H, W) raw LR frames in [0, 1], center = N // 2 -> (B, 1, 4H, 4W)."""
        b, n, h, w = burst.shape
        m = self.align.multiple
        ph, pw = (-h) % m, (-w) % m
        x = F.pad(burst, (0, pw, 0, ph), mode='replicate') if ph or pw else burst
        hp, wp = x.shape[-2:]
        with torch.autocast('cuda', enabled=False):
            warped, conf, _ = self.align(x)
        inp = torch.stack([warped, conf], 2).reshape(b * n, 2, hp, wp).to(burst.dtype)
        feat = self.act(self.fuse(self.stem(inp).reshape(b, -1, hp, wp)))
        feat = feat + self.body_tail(self.body(feat))
        out = self.head(feat)[..., :4 * h, :4 * w]
        base = F.interpolate(burst[:, self.center_idx:self.center_idx + 1], scale_factor=4,
                             mode='bicubic', align_corners=False)
        return (out + base).clamp(0, 1)


if __name__ == '__main__':
    model = PAFuNet()
    print(f'PAFuNet parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')
    x = torch.rand(1, 9, 64, 80)
    print('input', x.shape, '-> output', model(x).shape)
