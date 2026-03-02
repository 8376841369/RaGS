from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class ProjectionMetrics:
    mse: float
    psnr: float
    ssim_like: float


def mse(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((x - y) ** 2))


def psnr(x: np.ndarray, y: np.ndarray, data_range: float = 1.0) -> float:
    err = mse(x, y)
    if err <= 1.0e-12:
        return 99.0
    return float(20.0 * math.log10(data_range) - 10.0 * math.log10(err))


def ssim_like(x: np.ndarray, y: np.ndarray) -> float:
    # Lightweight global SSIM-like score to avoid heavy dependencies.
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    c1 = (0.01**2)
    c2 = (0.03**2)
    mux = np.mean(x)
    muy = np.mean(y)
    sigx = np.var(x)
    sigy = np.var(y)
    sigxy = np.mean((x - mux) * (y - muy))
    num = (2 * mux * muy + c1) * (2 * sigxy + c2)
    den = (mux * mux + muy * muy + c1) * (sigx + sigy + c2)
    return float(num / (den + 1.0e-12))


def evaluate_projection_set(pred: Dict[str, np.ndarray], target: Dict[str, np.ndarray]) -> Dict[str, ProjectionMetrics]:
    out: Dict[str, ProjectionMetrics] = {}
    for k in ("ra", "rd", "da"):
        out[k] = ProjectionMetrics(
            mse=mse(pred[k], target[k]),
            psnr=psnr(pred[k], target[k], data_range=1.0),
            ssim_like=ssim_like(pred[k], target[k]),
        )
    return out


def summarize_metrics(m: Dict[str, ProjectionMetrics]) -> Dict[str, float]:
    scalars: Dict[str, float] = {}
    for key, val in m.items():
        scalars[f"{key}_mse"] = val.mse
        scalars[f"{key}_psnr"] = val.psnr
        scalars[f"{key}_ssim_like"] = val.ssim_like
    scalars["avg_psnr"] = float(np.mean([m["ra"].psnr, m["rd"].psnr, m["da"].psnr]))
    scalars["avg_ssim_like"] = float(np.mean([m["ra"].ssim_like, m["rd"].ssim_like, m["da"].ssim_like]))
    return scalars


def save_json(data: Dict, file_path: str) -> None:
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
