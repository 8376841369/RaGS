# RadarCube 3D Gaussian Compression

This project fits a compact set of 3D Gaussians to RadarCube tensors with shape `(R, D, A) = (500, 128, 240)`, inspired by RadarSplat's representation and compression workflow.

## Features

- RadarCube loading from `Pow_Frame_*.mat` (`radarCube` key).
- Stable preprocessing (`log1p` + percentile clipping + normalization).
- 3D Gaussian parameterization (`means`, `scales`, `quats`, `amps`, `noise_logits`).
- Two fitting modes:
  - `multi-proj` (default): fits RA/RD/DA projections.
  - `cube-direct`: directly fits full 3D cube.
- Parameter codec for quantized compression and decompression.
- Evaluation report with reconstruction metrics and compression ratio.

## Quick Start

1) Install dependencies:

```bash
pip install -r requirements.txt
```

2) Train on one RadarCube:

```bash
bash scripts/run_train.sh
```

3) Evaluate from saved outputs:

```bash
bash scripts/run_eval.sh
```

## Main Files

- `src/data/dataset.py`: loading and preprocessing RadarCube.
- `src/model/gaussian_cube.py`: 3D Gaussian model and render functions.
- `src/train.py`: fitting, visualization, export, compression.
- `src/compress/codec.py`: quantization codec and size report.
- `src/eval/metrics.py`: reconstruction and compression metrics.

## Notes

- Default config points to `Pow_Frame_684.mat`.
- `multi-proj` is recommended for memory stability on large cubes.
- For higher fidelity, increase `num_gaussians` and training steps.
