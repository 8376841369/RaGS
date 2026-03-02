#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

EXP_NAME="${1:-pow_frame_684_mvp}"
python3 src/eval_report.py \
  --config configs/base.yaml \
  --exp-dir "${ROOT_DIR}/outputs/${EXP_NAME}"
