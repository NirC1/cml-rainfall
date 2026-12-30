"""Gaussian synthesis and zero-exterior transport on one-kilometre samples."""

from itertools import product
from typing import NamedTuple

import numpy as np
import torch
from scipy import linalg
from torch.nn import functional as F

SIDE = 30
PHYSICAL_HALO = 6
PHYSICAL_SIDE = 42
ANCHOR_HALO = 12
ANCHOR_SIDE = 54
SIGMA_KM = 1.25
Q_SD_MM_H = 0.85
LIMITS = (1.5, 1.5, 0.06)


def initial_fields(H, readings):
    """Fixed GP initializer, with amplitude SD 3, width 2.5 and noise SD .20."""
    row, col = np.indices((SIDE, SIDE)).reshape(2, -1)
    distance_squared = (row[:, None] - row) ** 2 + (col[:, None] - col) ** 2
    covariance = 9 * np.exp(-distance_squared / (2 * 2.5**2))
    cross = (H @ covariance).T
    observed_covariance = (H @ cross) + 0.20**2 * np.eye(H.shape[0])
    gain = linalg.solve(observed_covariance, cross.T, assume_a="pos").T
    return np.ascontiguousarray(readings @ gain.T)


def device_csr(matrix, device):
    matrix = matrix.tocsr()
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, device=device),
        torch.as_tensor(matrix.indices, device=device),
        torch.as_tensor(matrix.data, device=device),
        size=matrix.shape,
        device=device,
        check_invariants=True,
    )


def gaussian_kernel(side, *, device):
    nodes = torch.arange(side, dtype=torch.float64, device=device)
    distance = nodes[:, None] - nodes[None, :]
    kernel = torch.exp(-0.5 * (distance / SIGMA_KM).square())
    return kernel / kernel.sum(dim=1, keepdim=True)


def apply_separable(field, kernel):
    horizontal = field @ kernel.T
    return (horizontal.transpose(-2, -1) @ kernel.T).transpose(-2, -1).contiguous()


def node_grid(side, *, device, dtype):
    axis = torch.arange(side, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


def warp_grid(base, motion, times, side):
    displacement = motion[:, None, :2] * times[None, :, None]
    departure = base[None, None] - displacement[:, :, None, None, :]
    return departure * (2 / (side - 1)) - 1


def gains(motion, times):
    return torch.exp(motion[:, 2:3] * times[None])


def sample_roi(field, motion, times, roi, *, grid=None):
    if grid is None:
        grid = warp_grid(roi, motion, times, field.shape[-1])
    grid = grid.reshape(len(field), len(times) * SIDE, SIDE, 2)
    values = F.grid_sample(
        field[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    return (
        values.reshape(len(field), len(times), SIDE, SIDE) * gains(motion, times)[:, :, None, None]
    )


def translate_numpy(field, motion):
    lower = np.floor(motion[:2]).astype(int)
    fraction = motion[:2] - lower
    weights = ((1.0 - fraction[0], fraction[0]), (1.0 - fraction[1], fraction[1]))
    side = field.shape[-1]
    result = np.zeros_like(field)
    for offset_x, offset_y in product((0, 1), repeat=2):
        dx, dy = lower + (offset_x, offset_y)
        source_x = slice(max(0, -dx), min(side, side - dx))
        source_y = slice(max(0, -dy), min(side, side - dy))
        target_x = slice(max(0, dx), min(side, side + dx))
        target_y = slice(max(0, dy), min(side, side + dy))
        result[..., target_y, target_x] += (
            weights[0][offset_x] * weights[1][offset_y] * field[..., source_y, source_x]
        )
    return np.exp(motion[2]) * result


def warm_trajectory(latent, motion):
    roi = slice(ANCHOR_HALO - PHYSICAL_HALO, ANCHOR_HALO - PHYSICAL_HALO + PHYSICAL_SIDE)
    shifted = np.stack(
        [
            np.stack(
                [translate_numpy(field, time * parameters)[roi, roi] for time in (-3, -2, -1)]
                + [field[roi, roi]]
            )
            for field, parameters in zip(latent, motion, strict=True)
        ]
    )
    return np.ascontiguousarray(shifted)


class TranslationPlan(NamedTuple):
    forward: torch.Tensor
    transpose: torch.Tensor
    weights: torch.Tensor


class BilinearTransport:
    """One constant four-corner pullback and its matrix transpose per window."""

    def __init__(self, side, device):
        self.pad = int(np.ceil(LIMITS[0]))
        self.width = side + 2 * self.pad
        coordinates = torch.arange(side, device=device, dtype=torch.int64)
        self.centers = (
            (coordinates[:, None] + self.pad) * self.width + coordinates + self.pad
        ).flatten()

    def plan(self, motion):
        lower = motion[:, :2].floor()
        fraction_x, fraction_y = (motion[:, :2] - lower).unbind(dim=1)
        x, y = lower.to(dtype=torch.int64).unbind(dim=1)
        step = x + self.width * y
        shifts = torch.stack((step, step + 1, step + self.width, step + self.width + 1), dim=1)
        forward = (self.centers[:, None] - shifts[:, None, :]).flatten(1)
        transpose = (self.centers[:, None] + shifts[:, None, :]).flatten(1)
        weights = torch.stack(
            (
                (1 - fraction_x) * (1 - fraction_y),
                fraction_x * (1 - fraction_y),
                (1 - fraction_x) * fraction_y,
                fraction_x * fraction_y,
            ),
            dim=1,
        )
        return TranslationPlan(forward, transpose, weights * motion[:, 2:3].exp())

    def apply(self, fields, plan, *, adjoint=False):
        indices = plan.transpose if adjoint else plan.forward
        extended = F.pad(fields, (self.pad,) * 4).flatten(-2)
        source = extended.gather(-1, indices[:, None].expand(-1, fields.shape[1], -1))
        return (source.reshape(len(fields), -1, 4) @ plan.weights[..., None]).reshape_as(fields)


def rollout(last, motion, device):
    fields = torch.as_tensor(last, device=device, dtype=torch.float64).reshape(
        -1, 1, PHYSICAL_SIDE, PHYSICAL_SIDE
    )
    parameters = torch.as_tensor(motion, device=device, dtype=fields.dtype)
    transport = BilinearTransport(PHYSICAL_SIDE, device)
    plan = transport.plan(parameters)
    frames = []
    for lead in range(7):
        frames.append(fields.flatten(-2))
        if lead < 6:
            fields = transport.apply(fields, plan)
    return torch.cat(frames, dim=1).cpu().numpy()


def crop(fields):
    return fields[..., PHYSICAL_HALO : PHYSICAL_HALO + SIDE, PHYSICAL_HALO : PHYSICAL_HALO + SIDE]
