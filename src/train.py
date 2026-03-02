from __future__ import annotations

import argparse
import os
import random
import sys
import time
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_THIS_DIR)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from compress.codec import compress_model_file, decode_and_export_npz
from data.dataset import PreprocessConfig, load_preprocessed_item, resolve_input_files
from eval.metrics import evaluate_projection_set, save_json, summarize_metrics
from model.gaussian_cube import CubeShape, GaussianCubeModel, export_model_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def to_tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(x).float().to(device)


def save_projection_viz(target: Dict[str, np.ndarray], pred: Dict[str, np.ndarray], out_path: str) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), dpi=140)
    keys = ["ra", "rd", "da"]
    for i, k in enumerate(keys):
        axes[i, 0].imshow(target[k], aspect="auto", vmin=0.0, vmax=1.0)
        axes[i, 0].set_title(f"target {k.upper()}")
        axes[i, 0].axis("off")
        axes[i, 1].imshow(pred[k], aspect="auto", vmin=0.0, vmax=1.0)
        axes[i, 1].set_title(f"pred {k.upper()}")
        axes[i, 1].axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3D Gaussian model for RadarCube compression")
    parser.add_argument("--config", type=str, default=os.path.join(_SRC_DIR, "..", "configs", "base.yaml"))
    parser.add_argument("--input", type=str, default=None, help="Override data.input_path")
    parser.add_argument("--steps", type=int, default=None, help="Override training.num_steps")
    parser.add_argument("--gaussians", type=int, default=None, help="Override training.num_gaussians")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    if args.input is not None:
        cfg["data"]["input_path"] = args.input
    if args.steps is not None:
        cfg["training"]["num_steps"] = int(args.steps)
    if args.gaussians is not None:
        cfg["training"]["num_gaussians"] = int(args.gaussians)

    out_dir = os.path.join(cfg["output"]["root_dir"], cfg["output"]["exp_name"])
    os.makedirs(out_dir, exist_ok=True)
    save_json(cfg, os.path.join(out_dir, "resolved_config.json"))

    files = resolve_input_files(cfg["data"]["input_path"])
    target_file = files[0]

    preprocess_cfg = PreprocessConfig(**cfg["data"]["preprocess"])
    cube_np, projs_np = load_preprocessed_item(
        target_file,
        data_key=cfg["data"]["data_key"],
        preprocess_cfg=preprocess_cfg,
    )

    device_str = cfg["training"]["device"]
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    shape = CubeShape(r=cube_np.shape[0], d=cube_np.shape[1], a=cube_np.shape[2])
    model = GaussianCubeModel(
        num_gaussians=cfg["training"]["num_gaussians"],
        cube_shape=shape,
        device=device.type,
    ).to(device)
    model.init_from_projection_peaks(to_tensor(projs_np["ra"], device))

    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["lr"]))

    mode = cfg["training"]["mode"]
    chunk = int(cfg["training"]["gaussian_chunk"])
    target_projs_t = {k: to_tensor(v, device) for k, v in projs_np.items()}
    target_cube_t = to_tensor(cube_np, device)
    proj_w = cfg["training"]["projection_weights"]

    losses = []
    t0 = time.time()
    for step in range(int(cfg["training"]["num_steps"])):
        optimizer.zero_grad(set_to_none=True)

        preds = model.render_projections(chunk_size=chunk)
        loss = 0.0
        loss = loss + float(proj_w["ra"]) * torch.mean(torch.abs(preds["ra"] - target_projs_t["ra"]))
        loss = loss + float(proj_w["rd"]) * torch.mean(torch.abs(preds["rd"] - target_projs_t["rd"]))
        loss = loss + float(proj_w["da"]) * torch.mean(torch.abs(preds["da"] - target_projs_t["da"]))

        if mode == "cube-direct":
            cube_pred = model.render_cube(chunk_size=max(4, chunk // 8))
            loss = loss + float(proj_w["cube"]) * torch.mean(torch.abs(cube_pred - target_cube_t))

        p = model.decode_params()
        sparsity = torch.mean(p["amps"])
        scale_reg = torch.mean(p["scales"])
        loss = loss + float(cfg["training"]["sparsity_weight"]) * sparsity
        loss = loss + float(cfg["training"]["scale_reg_weight"]) * scale_reg

        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

        if step % int(cfg["training"]["log_every"]) == 0 or step == int(cfg["training"]["num_steps"]) - 1:
            print(f"step={step:04d} loss={float(loss.item()):.6f}")

        if step % int(cfg["training"]["viz_every"]) == 0 or step == int(cfg["training"]["num_steps"]) - 1:
            with torch.no_grad():
                pred_np = {k: v.detach().cpu().numpy() for k, v in model.render_projections(chunk_size=chunk).items()}
            save_projection_viz(
                target=projs_np,
                pred=pred_np,
                out_path=os.path.join(out_dir, f"projections_step_{step:04d}.png"),
            )

    elapsed = time.time() - t0
    print(f"training done in {elapsed:.2f}s")

    with torch.no_grad():
        pred_np = {k: v.detach().cpu().numpy() for k, v in model.render_projections(chunk_size=chunk).items()}
        if mode == "cube-direct":
            pred_cube = model.render_cube(chunk_size=max(4, chunk // 8)).detach().cpu().numpy()
        else:
            pred_cube = None

    metrics = evaluate_projection_set(pred_np, projs_np)
    metrics_summary = summarize_metrics(metrics)
    metrics_summary["source_file"] = target_file
    metrics_summary["training_seconds"] = elapsed
    if pred_cube is not None:
        metrics_summary["cube_mse"] = float(np.mean((pred_cube - cube_np) ** 2))

    np.save(os.path.join(out_dir, "losses.npy"), np.array(losses, dtype=np.float32))
    save_json(metrics_summary, os.path.join(out_dir, "metrics_pre_compress.json"))
    save_projection_viz(projs_np, pred_np, os.path.join(out_dir, "projections_final.png"))

    params = export_model_parameters(model)
    model_npz = os.path.join(out_dir, "model_params.npz")
    np.savez_compressed(model_npz, **params)

    codec_dir = os.path.join(out_dir, "codec")
    codec_meta = compress_model_file(model_npz, codec_dir, cfg["codec"])
    mat_size = os.path.getsize(target_file)
    codec_size = codec_meta["compressed_codec_bytes"]
    codec_meta["source_mat_bytes"] = int(mat_size)
    codec_meta["compression_ratio_vs_source_mat"] = float(mat_size / max(codec_size, 1))
    decoded_npz = os.path.join(codec_dir, "decoded_model_params.npz")
    decode_and_export_npz(codec_dir, decoded_npz)
    save_json(codec_meta, os.path.join(out_dir, "compression_report.json"))

    print(f"artifacts saved to: {out_dir}")


if __name__ == "__main__":
    main()
