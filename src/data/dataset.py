from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import scipy.io as sio


@dataclass
class PreprocessConfig:
    clip_percentile_low: float = 0.5
    clip_percentile_high: float = 99.5
    eps: float = 1.0e-6
    use_log1p: bool = True


def _to_float32(cube: np.ndarray) -> np.ndarray:
    cube = np.asarray(cube)
    if cube.dtype != np.float32:
        cube = cube.astype(np.float32)
    return cube


def preprocess_cube(cube: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    x = _to_float32(cube)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.maximum(x, 0.0)
    if cfg.use_log1p:
        x = np.log1p(x + cfg.eps)

    lo = np.percentile(x, cfg.clip_percentile_low)
    hi = np.percentile(x, cfg.clip_percentile_high)
    if hi <= lo:
        hi = lo + cfg.eps
    x = np.clip(x, lo, hi)
    x = (x - lo) / (hi - lo + cfg.eps)
    return x.astype(np.float32)


def compute_projections(cube: np.ndarray) -> Dict[str, np.ndarray]:
    # cube shape: [R, D, A]
    ra = cube.max(axis=1)  # [R, A]
    rd = cube.max(axis=2)  # [R, D]
    da = cube.max(axis=0)  # [D, A]
    return {
        "ra": _normalize01_np(ra).astype(np.float32),
        "rd": _normalize01_np(rd).astype(np.float32),
        "da": _normalize01_np(da).astype(np.float32),
    }


def _normalize01_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx <= mn:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn + 1.0e-6)


def load_radar_cube(mat_path: str, data_key: str = "radarCube") -> np.ndarray:
    mat = sio.loadmat(mat_path)
    if data_key not in mat:
        keys = ", ".join(sorted([k for k in mat.keys() if not k.startswith("__")]))
        raise KeyError(f"Key '{data_key}' not found in {mat_path}. Available keys: {keys}")
    cube = _to_float32(mat[data_key])
    if cube.ndim != 3:
        raise ValueError(f"Expected 3D cube, got shape {cube.shape}")
    return cube


def resolve_input_files(input_path: str) -> List[str]:
    if os.path.isdir(input_path):
        files = sorted(glob.glob(os.path.join(input_path, "Pow_Frame_*.mat")))
    else:
        files = [input_path] if os.path.isfile(input_path) else sorted(glob.glob(input_path))
    if not files:
        raise FileNotFoundError(f"No .mat files found from input_path={input_path}")
    return files


def load_preprocessed_item(
    mat_path: str,
    data_key: str,
    preprocess_cfg: PreprocessConfig,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    cube_raw = load_radar_cube(mat_path, data_key=data_key)
    cube = preprocess_cube(cube_raw, preprocess_cfg)
    projs = compute_projections(cube)
    return cube, projs
