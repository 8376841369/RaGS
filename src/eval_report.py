from __future__ import annotations

import argparse
import os
import sys
from typing import Dict

import numpy as np
import yaml

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_THIS_DIR)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from data.dataset import PreprocessConfig, load_preprocessed_item, resolve_input_files
from eval.metrics import evaluate_projection_set, save_json, summarize_metrics
from model.gaussian_cube import render_projections_from_params


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate decoded/compressed 3D Gaussian model")
    parser.add_argument("--config", type=str, default=os.path.join(_SRC_DIR, "..", "configs", "base.yaml"))
    parser.add_argument("--exp-dir", type=str, required=True, help="Path like outputs/<exp_name>")
    parser.add_argument("--decoded-npz", type=str, default=None, help="Optional override for decoded model npz")
    args = parser.parse_args()

    cfg = load_config(args.config)
    preprocess_cfg = PreprocessConfig(**cfg["data"]["preprocess"])
    files = resolve_input_files(cfg["data"]["input_path"])
    cube, target = load_preprocessed_item(files[0], cfg["data"]["data_key"], preprocess_cfg)
    cube_shape = tuple(int(v) for v in cube.shape)

    decoded_npz = args.decoded_npz or os.path.join(args.exp_dir, "codec", "decoded_model_params.npz")
    arr = np.load(decoded_npz)
    params = {k: arr[k] for k in ("means", "scales", "amps", "noise_probs", "quats")}

    pred = render_projections_from_params(params, cube_shape=cube_shape, chunk_size=128, device="cpu")
    m = evaluate_projection_set(pred, target)
    summary = summarize_metrics(m)
    summary["decoded_npz"] = decoded_npz
    save_json(summary, os.path.join(args.exp_dir, "metrics_post_compress.json"))
    print("post-compression metrics:")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.6f}")
        else:
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
