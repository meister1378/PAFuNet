# PAFuNet

**Phase-Aligned Fusion Network**: real-time multi-frame (burst) x4 super-resolution for thermal video.

- 4.26M parameters, 9-frame burst
- 39.7 FPS (fp16, 256x320 -> 1024x1280, RTX 4090)
- FFT phase-correlation alignment inside the network (no flow network, no pre-alignment), residual body,
  PixelShuffle x4; trained with face- and vehicle-region discriminators

## Architecture

<div align="center">
	<img src="img/architecture.png" width="90%"/>
</div>

## Structure

```
.
├── model.py                  PAFuNet
├── phase_align.py            FFT phase-correlation alignment
├── infer.py                  inference CLI
├── ckpt_crypto.py            encrypted checkpoint loader
├── demo/                     input and PAFuNet videos (4 samples)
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

`--frames-dir`: consecutive low-resolution grayscale frames.

## Results

<div align="center">
	<img src="img/result_comparison.png" width="90%"/>
</div>

FLIR-IVSR test split (sequences 0510-0644), x4 zoom of sequence 0512. Same training data as
[BIASRNet](https://github.com/meister1378/BiaSRNet).

| | BIASRNet | PAFuNet |
|---|---|---|
| Params | 10.03M | **4.26M** |
| PSNR | **40.46 dB** | 39.82 dB |
| LPIPS (lower is better) | 0.175 | **0.082** |
| Vehicle crops, PSNR / LPIPS | 35.69 / 0.187 | **36.64 / 0.065** |
| Face crops, PSNR / LPIPS | 31.13 / 0.116 | **31.71 / 0.066** |

<div align="center">
	<img src="img/result_vehicles.png" width="45%"/>
	<img src="img/result_faces.png" width="45%"/>
</div>

Added detail is plausible, not guaranteed to be real; not for identification.

## Demo

Left: low-resolution input, right: PAFuNet (x4). First 3 s of each clip; full videos in [`demo/`](demo).

| | |
|---|---|
| <img src="img/demo_exp1.gif" width="100%"/> | <img src="img/demo_exp2.gif" width="100%"/> |
| Sample 1 ([input](demo/exp1_input.mp4) / [PAFuNet](demo/exp1_pafunet.mp4)) | Sample 2 ([input](demo/exp2_input.mp4) / [PAFuNet](demo/exp2_pafunet.mp4)) |
| <img src="img/demo_irval01.gif" width="100%"/> | <img src="img/demo_irval06.gif" width="100%"/> |
| Sample 3 ([input](demo/irval01_input.mp4) / [PAFuNet](demo/irval01_pafunet.mp4)) | Sample 4 ([input](demo/irval06_input.mp4) / [PAFuNet](demo/irval06_pafunet.mp4)) |

## Spatial resolution (MTF)

ISO 12233 slanted-edge measurement on 77 real edges (median), FLIR-IVSR test HR frames.

| | MTF50 (cy/px) | MTF10 (cy/px) | 10-90 % edge width | MTF50 / GT |
|---|---|---|---|---|
| Ground truth | 0.098 | 0.272 | 6.1 px | 1.00 |
| PAFuNet | 0.107 | 0.274 | 6.2 px | 1.02 |

## License

All rights reserved.

## Data

- [IRVAL](https://huggingface.co/datasets/zytlhy/IRVAL) (CC-BY-4.0)
- [OpenThermalAction](https://huggingface.co/datasets/issai/OpenThermalAction) (MIT)
- FLIR-IVSR (GPL-3.0), train split 0000-0509 only
- [TFW](https://huggingface.co/datasets/issai/TFW) thermal faces (MIT)
- Teledyne FLIR ADAS v2 thermal (non-commercial license)
