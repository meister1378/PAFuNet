"""Run PAFuNet on real low-resolution thermal frames (no synthetic degradation -- the
production inference path, for frames that are already your sensor's native LR output).

Takes a directory of consecutive grayscale LR frames and restores every frame (x4).
Alignment is built into the network (phase correlation), so no pre-alignment step.
At sequence ends the 9-frame window is clamped (edge frames repeated).

Usage:
    python infer.py --frames-dir /path/to/lr_frames --ckpt ./checkpoints/pafunet.pth.enc --out-dir ./out --fp16
"""
import argparse
import os
import time

import cv2
import numpy as np
import torch

from ckpt_crypto import load_checkpoint
from model import PAFuNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--frames-dir', required=True, help='directory of consecutive grayscale LR frames')
    p.add_argument('--ckpt', default='./checkpoints/pafunet.pth.enc')
    p.add_argument('--out-dir', default='./out')
    p.add_argument('--fp16', action='store_true', help='fp16 autocast on CUDA (real-time path)')
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(args.frames_dir) if f.lower().endswith(('.png', '.jpg', '.bmp', '.tif', '.tiff')))
    frames = [cv2.imread(os.path.join(args.frames_dir, f), cv2.IMREAD_GRAYSCALE) for f in files]
    lr = torch.from_numpy(np.stack(frames).astype(np.float32) / 255.0).to(device)

    model = PAFuNet().to(device).eval()
    model.load_state_dict(load_checkpoint(args.ckpt, map_location=device))
    half, n = model.n_frames // 2, len(frames)
    use_fp16 = args.fp16 and device == 'cuda'
    t0 = time.time()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=use_fp16):
        for t in range(n):
            idx = [min(max(i, 0), n - 1) for i in range(t - half, t + half + 1)]
            pred = model(lr[idx][None]).float().clamp(0, 1)
            out = (pred[0, 0].cpu().numpy() * 255 + 0.5).astype(np.uint8)
            cv2.imwrite(os.path.join(args.out_dir, os.path.splitext(files[t])[0] + '.png'), out)
    print(f'restored {n} frames -> {args.out_dir} ({(time.time() - t0) / n * 1000:.1f} ms/frame incl. I/O)')


if __name__ == '__main__':
    main()
