from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from torch import Tensor


@dataclass
class CubeShape:
    r: int
    d: int
    a: int


class GaussianCubeModel(torch.nn.Module):
    """3D Gaussian mixture for RadarCube reconstruction.

    This implementation uses axis-aligned scales for stability in the MVP.
    Quaternion parameters are included for future extension and compression parity.
    """

    def __init__(self, num_gaussians: int, cube_shape: CubeShape, device: str = "cuda") -> None:
        super().__init__()
        self.num_gaussians = int(num_gaussians)
        self.shape = cube_shape
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.means_unconstrained = torch.nn.Parameter(torch.randn(self.num_gaussians, 3, device=self.device) * 0.1)
        self.log_scales = torch.nn.Parameter(torch.zeros(self.num_gaussians, 3, device=self.device))
        self.log_amps = torch.nn.Parameter(torch.zeros(self.num_gaussians, 1, device=self.device))
        self.noise_logits = torch.nn.Parameter(torch.zeros(self.num_gaussians, 1, device=self.device))
        self.quats_raw = torch.nn.Parameter(torch.randn(self.num_gaussians, 4, device=self.device))

    @property
    def dims(self) -> Tensor:
        return torch.tensor([self.shape.r, self.shape.d, self.shape.a], dtype=torch.float32, device=self.device)

    def decode_params(self) -> Dict[str, Tensor]:
        means = torch.sigmoid(self.means_unconstrained) * (self.dims - 1.0)
        scales = torch.exp(self.log_scales).clamp(0.3, 60.0)
        amps = torch.exp(self.log_amps).squeeze(-1)
        noise_probs = torch.sigmoid(self.noise_logits).squeeze(-1)
        quats = self.quats_raw / (torch.norm(self.quats_raw, dim=-1, keepdim=True) + 1.0e-8)
        return {
            "means": means,
            "scales": scales,
            "amps": amps,
            "noise_probs": noise_probs,
            "quats": quats,
        }

    @torch.no_grad()
    def init_from_projection_peaks(self, target_ra: Tensor) -> None:
        # target_ra shape [R, A]. We seed means on strong RA locations.
        r, a = target_ra.shape
        flat = target_ra.reshape(-1)
        k = min(self.num_gaussians, flat.numel())
        vals, idx = torch.topk(flat, k=k, largest=True)
        rr = (idx // a).float()
        aa = (idx % a).float()
        dd = torch.full_like(rr, fill_value=(self.shape.d - 1.0) / 2.0)
        means = torch.stack([rr, dd, aa], dim=-1)

        if k < self.num_gaussians:
            pad = self.num_gaussians - k
            rand_means = torch.stack(
                [
                    torch.randint(0, self.shape.r, (pad,), device=self.device).float(),
                    torch.randint(0, self.shape.d, (pad,), device=self.device).float(),
                    torch.randint(0, self.shape.a, (pad,), device=self.device).float(),
                ],
                dim=-1,
            )
            means = torch.cat([means, rand_means], dim=0)
            vals = torch.cat([vals, torch.full((pad,), 1.0e-3, device=self.device)], dim=0)

        norm_means = means / (self.dims - 1.0 + 1.0e-6)
        norm_means = norm_means.clamp(1.0e-4, 1.0 - 1.0e-4)
        self.means_unconstrained.copy_(torch.log(norm_means / (1.0 - norm_means)))
        self.log_scales.fill_(np.log(2.0))
        self.log_amps.copy_(torch.log(vals.clamp_min(1.0e-6)).unsqueeze(-1))
        self.noise_logits.fill_(-2.2)

    def _axis_kernels(self, params: Dict[str, Tensor], axis_len: int, axis_id: int) -> Tensor:
        coords = torch.arange(axis_len, device=self.device, dtype=torch.float32)[None, :]  # [1, L]
        mu = params["means"][:, axis_id : axis_id + 1]  # [N,1]
        sigma = params["scales"][:, axis_id : axis_id + 1]  # [N,1]
        return torch.exp(-0.5 * ((coords - mu) / (sigma + 1.0e-6)) ** 2)  # [N,L]

    def render_projections(self, chunk_size: int = 128) -> Dict[str, Tensor]:
        p = self.decode_params()
        gr = self._axis_kernels(p, self.shape.r, axis_id=0)  # [N,R]
        gd = self._axis_kernels(p, self.shape.d, axis_id=1)  # [N,D]
        ga = self._axis_kernels(p, self.shape.a, axis_id=2)  # [N,A]

        ra = torch.zeros((self.shape.r, self.shape.a), device=self.device)
        rd = torch.zeros((self.shape.r, self.shape.d), device=self.device)
        da = torch.zeros((self.shape.d, self.shape.a), device=self.device)

        for s in range(0, self.num_gaussians, chunk_size):
            e = min(self.num_gaussians, s + chunk_size)
            w = p["amps"][s:e] * (1.0 - p["noise_probs"][s:e])  # [C]
            g_r = gr[s:e]  # [C,R]
            g_d = gd[s:e]  # [C,D]
            g_a = ga[s:e]  # [C,A]

            sum_d = g_d.sum(dim=1)  # [C]
            sum_a = g_a.sum(dim=1)  # [C]
            sum_r = g_r.sum(dim=1)  # [C]

            ra = ra + torch.einsum("cr,ca,c->ra", g_r, g_a, w * sum_d)
            rd = rd + torch.einsum("cr,cd,c->rd", g_r, g_d, w * sum_a)
            da = da + torch.einsum("cd,ca,c->da", g_d, g_a, w * sum_r)

        return {"ra": _normalize01(ra), "rd": _normalize01(rd), "da": _normalize01(da)}

    def render_cube(self, chunk_size: int = 16) -> Tensor:
        # Memory-heavy mode, primarily for small-scale validation.
        p = self.decode_params()
        gr = self._axis_kernels(p, self.shape.r, axis_id=0)  # [N,R]
        gd = self._axis_kernels(p, self.shape.d, axis_id=1)  # [N,D]
        ga = self._axis_kernels(p, self.shape.a, axis_id=2)  # [N,A]

        cube = torch.zeros((self.shape.r, self.shape.d, self.shape.a), device=self.device)
        for s in range(0, self.num_gaussians, chunk_size):
            e = min(self.num_gaussians, s + chunk_size)
            w = p["amps"][s:e] * (1.0 - p["noise_probs"][s:e])  # [C]
            cube = cube + torch.einsum("cr,cd,ca,c->rda", gr[s:e], gd[s:e], ga[s:e], w)
        return _normalize01(cube)


def _normalize01(x: Tensor) -> Tensor:
    x_min = torch.amin(x)
    x_max = torch.amax(x)
    return (x - x_min) / (x_max - x_min + 1.0e-6)


def export_model_parameters(model: GaussianCubeModel) -> Dict[str, np.ndarray]:
    p = model.decode_params()
    out = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in p.items()}
    out["cube_shape"] = np.array([model.shape.r, model.shape.d, model.shape.a], dtype=np.int32)
    return out


def render_projections_from_params(
    params: Dict[str, np.ndarray],
    cube_shape: Tuple[int, int, int],
    chunk_size: int = 128,
    device: str = "cpu",
) -> Dict[str, np.ndarray]:
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    r, d, a = cube_shape
    means = torch.from_numpy(params["means"]).float().to(dev)
    scales = torch.from_numpy(params["scales"]).float().to(dev)
    amps = torch.from_numpy(params["amps"]).float().to(dev).reshape(-1)
    noise_probs = torch.from_numpy(params["noise_probs"]).float().to(dev).reshape(-1)

    def axis_kernels(axis_len: int, axis_id: int) -> Tensor:
        coords = torch.arange(axis_len, device=dev, dtype=torch.float32)[None, :]
        mu = means[:, axis_id : axis_id + 1]
        sig = scales[:, axis_id : axis_id + 1].clamp(0.3, 60.0)
        return torch.exp(-0.5 * ((coords - mu) / (sig + 1.0e-6)) ** 2)

    gr = axis_kernels(r, 0)
    gd = axis_kernels(d, 1)
    ga = axis_kernels(a, 2)
    n = means.shape[0]

    ra = torch.zeros((r, a), device=dev)
    rd = torch.zeros((r, d), device=dev)
    da = torch.zeros((d, a), device=dev)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        w = amps[s:e] * (1.0 - noise_probs[s:e])
        g_r = gr[s:e]
        g_d = gd[s:e]
        g_a = ga[s:e]
        sum_d = g_d.sum(dim=1)
        sum_a = g_a.sum(dim=1)
        sum_r = g_r.sum(dim=1)
        ra = ra + torch.einsum("cr,ca,c->ra", g_r, g_a, w * sum_d)
        rd = rd + torch.einsum("cr,cd,c->rd", g_r, g_d, w * sum_a)
        da = da + torch.einsum("cd,ca,c->da", g_d, g_a, w * sum_r)
    return {"ra": _normalize01(ra).cpu().numpy(), "rd": _normalize01(rd).cpu().numpy(), "da": _normalize01(da).cpu().numpy()}
