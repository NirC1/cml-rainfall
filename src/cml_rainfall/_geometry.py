"""Finite-path averages of bilinear nodal fields.

Flatten fields in row-major order with x varying fastest. Coordinates
outside the grid clamp to the nearest boundary on each axis.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


def _axis(values, name):
    axis = np.asarray(values, dtype=float)
    if axis.ndim != 1 or not len(axis) or not np.all(np.isfinite(axis)):
        raise ValueError(f"{name} must be a finite nonempty 1D axis")
    if np.any(np.diff(axis) <= 0):
        raise ValueError(f"{name} must increase strictly")
    return axis


def _axis_weights(coordinates, axis):
    if len(axis) == 1:
        index = np.zeros(len(coordinates), dtype=int)
        return index, index, np.ones(len(coordinates)), np.zeros(len(coordinates))
    c = np.clip(coordinates, axis[0], axis[-1])
    lower = np.clip(np.searchsorted(axis, c, side="right") - 1, 0, len(axis) - 2)
    fraction = (c - axis[lower]) / (axis[lower + 1] - axis[lower])
    return lower, lower + 1, 1 - fraction, fraction


def bilinear_sampling_weights(points, x, y):
    """CSR map from nodal samples to point values with edge clamping."""
    x, y = _axis(x, "x"), _axis(y, "y")
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points)):
        raise ValueError("points must be finite with shape (n,2)")
    x0, x1, wx0, wx1 = _axis_weights(points[:, 0], x)
    y0, y1, wy0, wy1 = _axis_weights(points[:, 1], y)
    columns = np.c_[y0 * len(x) + x0, y0 * len(x) + x1, y1 * len(x) + x0, y1 * len(x) + x1]
    values = np.c_[wy0 * wx0, wy0 * wx1, wy1 * wx0, wy1 * wx1]
    rows = np.repeat(np.arange(len(points)), 4)
    result = coo_matrix(
        (values.ravel(), (rows, columns.ravel())), shape=(len(points), len(x) * len(y))
    ).tocsr()
    result.eliminate_zeros()
    return result


def integrated_bilinear_operator(endpoints, x, y):
    """CSR H: each row is a full finite-path average, not a literal integral.

    Split at every crossed x/y nodal line, including where clamping begins.
    Basis weights on each segment are quadratic at most, so two-point Gaussian
    quadrature integrates them exactly up to roundoff. This concerns the
    represented interpolant, not a separate analytic continuous rain field.
    """
    x, y = _axis(x, "x"), _axis(y, "y")
    endpoints = np.asarray(endpoints, dtype=float)
    if endpoints.ndim != 3 or endpoints.shape[1:] != (2, 2):
        raise ValueError("endpoints must have shape (n,2,2)")
    if not np.all(np.isfinite(endpoints)):
        raise ValueError("endpoints must be finite")
    delta = endpoints[:, 1] - endpoints[:, 0]
    if not np.all(np.isfinite(delta)) or np.any(np.linalg.norm(delta, axis=1) == 0):
        raise ValueError("paths must have positive finite length")
    if not len(endpoints):
        return csr_matrix((0, len(x) * len(y)))
    all_points, all_scales, all_links = [], [], []
    for link, (start, step) in enumerate(zip(endpoints[:, 0], delta, strict=True)):
        breaks = [np.array([0.0, 1.0])]
        for j, knots in enumerate((x, y)):
            if step[j] != 0:
                t = (knots - start[j]) / step[j]
                breaks.append(t[(t > 0) & (t < 1)])
        bounds = np.unique(np.concatenate(breaks))
        half = np.diff(bounds) / 2
        middle = bounds[:-1] + half
        nodes = np.c_[middle - half / np.sqrt(3), middle + half / np.sqrt(3)].ravel()
        all_points.append(start + nodes[:, None] * step)
        all_scales.append(np.repeat(half, 2))
        all_links.append(np.full(len(nodes), link, dtype=int))
    sampled = bilinear_sampling_weights(np.concatenate(all_points), x, y).tocoo()
    scale, link_ids = np.concatenate(all_scales), np.concatenate(all_links)
    result = coo_matrix(
        (sampled.data * scale[sampled.row], (link_ids[sampled.row], sampled.col)),
        shape=(len(endpoints), len(x) * len(y)),
    ).tocsr()
    result.eliminate_zeros()
    return result
