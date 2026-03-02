from __future__ import annotations

import json
import os
from typing import Dict, Tuple

import numpy as np


def _quantize(arr: np.ndarray, bits: int) -> Tuple[np.ndarray, Dict[str, float]]:
    levels = (1 << bits) - 1
    a_min = float(np.min(arr))
    a_max = float(np.max(arr))
    if a_max <= a_min:
        q = np.zeros_like(arr, dtype=np.uint16)
        return q, {"min": a_min, "max": a_max, "bits": bits}
    norm = (arr - a_min) / (a_max - a_min)
    q = np.round(norm * levels)
    if bits <= 8:
        q = q.astype(np.uint8)
    elif bits <= 16:
        q = q.astype(np.uint16)
    else:
        q = q.astype(np.uint32)
    return q, {"min": a_min, "max": a_max, "bits": bits}


def _dequantize(q: np.ndarray, meta: Dict[str, float]) -> np.ndarray:
    bits = int(meta["bits"])
    levels = (1 << bits) - 1
    a_min = float(meta["min"])
    a_max = float(meta["max"])
    if a_max <= a_min:
        return np.full(q.shape, a_min, dtype=np.float32)
    norm = q.astype(np.float32) / float(levels)
    return norm * (a_max - a_min) + a_min


def _file_size(path: str) -> int:
    return int(os.path.getsize(path)) if os.path.isfile(path) else 0


def compress_model_file(model_npz_path: str, out_dir: str, codec_cfg: Dict) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    model = np.load(model_npz_path)

    arrays = {
        "means": model["means"],
        "scales": model["scales"],
        "amps": model["amps"],
        "noise_probs": model["noise_probs"],
        "quats": model["quats"],
        "cube_shape": model["cube_shape"],
    }

    bit_map = {
        "means": int(codec_cfg["means_bits"]),
        "scales": int(codec_cfg["scales_bits"]),
        "amps": int(codec_cfg["amps_bits"]),
        "noise_probs": int(codec_cfg["noise_bits"]),
        "quats": int(codec_cfg["quats_bits"]),
    }

    meta = {
        "format": "radarcube_3dgs_codec_v1",
        "arrays": {},
    }

    for name in ("means", "scales", "amps", "noise_probs", "quats"):
        q, q_meta = _quantize(arrays[name].astype(np.float32), bit_map[name])
        save_path = os.path.join(out_dir, f"{name}.npz")
        np.savez_compressed(save_path, q=q)
        q_meta["shape"] = list(arrays[name].shape)
        q_meta["file"] = f"{name}.npz"
        meta["arrays"][name] = q_meta

    cube_shape_path = os.path.join(out_dir, "cube_shape.npy")
    np.save(cube_shape_path, arrays["cube_shape"])
    meta["cube_shape_file"] = "cube_shape.npy"

    meta_path = os.path.join(out_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    original_size = _file_size(model_npz_path)
    compressed_size = (
        _file_size(meta_path)
        + _file_size(cube_shape_path)
        + sum(_file_size(os.path.join(out_dir, f"{name}.npz")) for name in ("means", "scales", "amps", "noise_probs", "quats"))
    )
    ratio = float(original_size / max(compressed_size, 1))

    return {
        "original_model_npz_bytes": original_size,
        "compressed_codec_bytes": compressed_size,
        "compression_ratio_vs_model_npz": ratio,
        "codec_dir": out_dir,
    }


def decode_and_export_npz(codec_dir: str, out_npz_path: str) -> None:
    with open(os.path.join(codec_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    arrs = {}
    for name, info in meta["arrays"].items():
        q = np.load(os.path.join(codec_dir, info["file"]))["q"]
        arr = _dequantize(q, info).astype(np.float32).reshape(info["shape"])
        arrs[name] = arr
    arrs["cube_shape"] = np.load(os.path.join(codec_dir, meta["cube_shape_file"]))
    np.savez_compressed(out_npz_path, **arrs)
