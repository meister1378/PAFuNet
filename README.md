# PAFuNet

**Phase-Aligned Fusion Network**: real-time multi-frame (burst) x4 super-resolution for thermal video.

- 4.26M parameters, 9-frame burst, 25.2 ms per frame (39.7 FPS) at 256x320 -> 1024x1280, fp16, RTX 4090
- FFT phase-correlation alignment inside the network (no optical-flow network, no deformable conv, no
  pre-alignment step), confidence-aware fusion, residual body, PixelShuffle x4
- Trained for detail: L1 + VGG perceptual + PatchGAN, plus face- and vehicle-region discriminators
  (training only; inference is the plain network)
- Diffusion refinement on top of it: PAFuDNet

## Architecture

<div align="center">
	<img src="img/architecture.png" width="90%"/>
</div>

## Structure

```
.
├── model.py                  PAFuNet
├── phase_align.py            PhaseAlign (tile FFT phase correlation, warp, confidence)
├── infer.py                  inference CLI
├── ckpt_crypto.py            encrypted checkpoint loader
└── checkpoints/pafunet.pth.enc
```

## Setup

```bash
pip install torch opencv-python numpy cryptography
```

## Checkpoints

The checkpoint is encrypted. Set the key (available from the author) before running:

```bash
export CKPT_KEY=<key>
```

## Inference

```bash
python infer.py --frames-dir /path/to/lr_frames \
    --ckpt ./checkpoints/pafunet.pth.enc --out-dir ./out [--fp16]
```

`--frames-dir`: consecutive low-resolution grayscale frames. Every frame is restored (the 9-frame window is
clamped at the sequence ends).

## Results

FLIR-IVSR test split (sequences 0510-0644, 3,240 frames), synthetic x4 degradation with one blur/noise level
per sequence. BIASRNet (same data+recipe) was retrained on the same data with the same loss recipe.

<div align="center">
	<img src="img/result_comparison.png" width="90%"/>
</div>

| | PSNR | LPIPS (lower is better) |
|---|---|---|
| Bicubic | 36.85 dB | 0.388 |
| BIASRNet (public) | 39.06 dB | - |
| BIASRNet (same data+recipe) | 40.46 dB | 0.175 |
| **PAFuNet** | 39.82 dB | **0.082** |

| | Value |
|---|---|
| Params | 4.26M |
| Latency (fp16) | 25.2 ms (39.7 FPS) |

### Vehicles and faces

Object crops from held-out FLIR-IVSR test sequences (PSNR / LPIPS). "PSNR-only" is the same network trained
without the perceptual and adversarial losses.

| | Vehicles | Faces |
|---|---|---|
| PSNR-only | 35.98 / 0.179 | 31.92 / 0.103 |
| **PAFuNet** | **36.64 / 0.065** | 31.71 / **0.066** |

<div align="center">
	<img src="img/result_vehicles.png" width="70%"/>
</div>

<div align="center">
	<img src="img/result_faces.png" width="70%"/>
</div>

Added detail is plausible but not guaranteed to be real; very small faces (~10 px in the input) do not get
reliable facial features. Not for identification or evidence.

## Spatial resolution (MTF)

ISO 12233 slanted-edge measurement on 77 real edges (median), FLIR-IVSR test HR frames.

| | MTF50 (cy/px) | MTF10 (cy/px) | 10-90 % edge width | MTF50 / GT |
|---|---|---|---|---|
| Ground truth | 0.098 | 0.272 | 6.1 px | 1.00 |
| Bicubic | 0.078 | 0.133 | 7.5 px | 0.84 |
| PAFuNet | 0.107 | 0.274 | 6.2 px | 1.02 |

## License

All rights reserved.

## Data

- [IRVAL](https://huggingface.co/datasets/zytlhy/IRVAL) (CC-BY-4.0)
- [OpenThermalAction](https://huggingface.co/datasets/issai/OpenThermalAction) (MIT)
- FLIR-IVSR (GPL-3.0), train split 0000-0509 only
- [TFW](https://huggingface.co/datasets/issai/TFW) thermal faces (MIT)
- Teledyne FLIR ADAS v2 thermal (non-commercial license), used in an intermediate fine-tuning stage
