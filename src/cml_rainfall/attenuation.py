"""Rain attenuation from bilinear fields along finite microwave paths."""

import numpy as np
from scipy import sparse

from ._geometry import bilinear_sampling_weights, integrated_bilinear_operator
from .model import _axis, _numeric, _snapshot


def _per_link(values, size, name):
    values = _numeric(values, name)
    if values.ndim == 0:
        values = np.full(size, values.item())
    if values.shape != (size,) or np.any(values <= 0.0):
        raise ValueError(f"{name} must be positive, scalar or one value per link")
    return _snapshot(values)


def _quadrature(endpoints, x, y, order):
    """Build point interpolation and normalized integration maps on t in [0,1]."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    points, scales, links = [], [], []
    for i, (start, end) in enumerate(endpoints):
        step = end - start
        # Include the outermost knots where constant edge extension begins.
        cuts = [np.array([0.0, 1.0])]
        for j, axis in enumerate((x, y)):
            if step[j] != 0.0:
                t = (axis - start[j]) / step[j]
                cuts.append(t[(t > 0.0) & (t < 1.0)])
        bounds = np.unique(np.concatenate(cuts))
        half = np.diff(bounds) / 2
        t = bounds[:-1, None] + half[:, None] * (1 + nodes)
        points.append(start + t.reshape(-1, 1) * step)
        scales.append((half[:, None] * weights).ravel())
        links.append(np.full(t.size, i, dtype=int))
    sample = bilinear_sampling_weights(np.concatenate(points), x, y)
    labels = np.concatenate(links)
    pool = sparse.csr_matrix(
        (np.concatenate(scales), (labels, np.arange(len(labels)))),
        shape=(len(endpoints), len(labels)),
    )
    return sample, pool, labels


class AttenuationOperator:
    """Integrate specific rain attenuation a * r**b (dB/km) along each path.

    endpoints_km is shaped (links, 2, 2), each endpoint in (x, y) order.
    x_km and y_km each specify 30 samples spaced one kilometre apart.
    Interpolation clamps to the nearest boundary coordinate outside this grid.
    a and b are positive scalars or vectors in link order for r in mm/h.
    By default length_km is the projected endpoint distance. Supply an original
    path length to scale the integral while retaining the projected geometry.

    Apply the power law to interpolated rain at Gauss-Legendre points, then
    integrate numerically with 'order' points per segment between grid lines.
    H is the separate arithmetic path-average CSR matrix. Both maps flatten
    fields in C order, with x varying fastest.
    """

    def __init__(self, endpoints_km, *, x_km, y_km, a, b, length_km=None, order=6):
        self.x_km, self.y_km = _axis(x_km, "x_km"), _axis(y_km, "y_km")
        paths = _numeric(endpoints_km, "endpoints_km")
        if paths.ndim != 3 or paths.shape[1:] != (2, 2) or not len(paths):
            raise ValueError("endpoints_km must have nonempty shape (links, 2, 2)")
        with np.errstate(over="ignore"):
            distance = np.hypot(*(paths[:, 1] - paths[:, 0]).T)
        if np.any(distance <= 0.0) or not np.isfinite(distance).all():
            raise ValueError("Each projected path must have positive finite length")
        if (
            isinstance(order, (bool, np.bool_))
            or not isinstance(order, (int, np.integer))
            or order < 2
        ):
            raise ValueError("order must be an integer of at least 2")
        self.order = int(order)
        self.endpoints_km = _snapshot(paths)
        self.a = _per_link(a, len(paths), "a")
        self.b = _per_link(b, len(paths), "b")
        self.length_km = _per_link(
            distance if length_km is None else length_km, len(paths), "length_km"
        )
        with np.errstate(over="ignore"):
            self.kL = _per_link(self.a * self.length_km, len(paths), "a * length_km")
        self.H = integrated_bilinear_operator(paths, self.x_km, self.y_km)
        self._sample, self._pool, labels = _quadrature(paths, self.x_km, self.y_km, self.order)
        self._exponents = self.b[labels]

    def predict_db(self, fields_mm_h):
        """Accept nonnegative rates (..., 30, 30) or (..., 900), return (..., links)."""
        fields = _numeric(fields_mm_h, "fields_mm_h")
        if fields.shape[-2:] == (30, 30):
            fields = fields.reshape(*fields.shape[:-2], 900)
        if fields.shape[-1:] != (900,) or np.any(fields < 0.0):
            raise ValueError("Expected nonnegative fields with shape (..., 30, 30) or (..., 900)")
        rates = self._sample @ fields.reshape(-1, 900).T
        with np.errstate(over="raise", invalid="raise"):
            db = (self._pool @ (rates ** self._exponents[:, None])).T * self.kL
        if not np.isfinite(db).all():
            raise FloatingPointError("Attenuation exceeds the float64 range")
        return db.reshape(*fields.shape[:-1], len(self.b))

    def on_device(self, device, *, mean_power=False):
        """Compile float64 PyTorch maps for fitting. The optional control powers Hx."""
        if not isinstance(mean_power, (bool, np.bool_)):
            raise ValueError("mean_power must be boolean")
        return _DeviceAttenuation(self, device, mean_power)


class _DeviceAttenuation:
    """Sparse forward and transpose products for nonnegative (batch, 900) tensors."""

    def __init__(self, operator, device, mean_power):
        import torch

        from ._numerics import device_csr

        self.b = torch.tensor(operator.b, dtype=torch.float64, device=device)
        self.kL = torch.tensor(operator.kL, dtype=torch.float64, device=device)
        sample = operator.H if mean_power else operator._sample
        self._sample = device_csr(sample, device)
        self._sample_t = device_csr(sample.T, device)
        self._pool = self._pool_t = None
        self._powers = self.b
        if not mean_power:
            self._pool = device_csr(operator._pool, device)
            self._pool_t = device_csr(operator._pool.T, device)
            self._powers = torch.tensor(operator._exponents, dtype=torch.float64, device=device)

    def predict(self, flat):
        """Return (batch, links) rain attenuation, preserving exact zeros."""
        rates = self._sample @ flat.T.contiguous()
        powered = rates.pow(self._powers[:, None])
        means = powered if self._pool is None else self._pool @ powered
        return means.T * self.kL

    def vjp(self, flat, score):
        """Apply the transposed Jacobian to (batch, links) scores.

        Below 1e-6 mm/h use the slope at 1e-6, including at dry samples
        where b < 1 gives an unbounded right derivative. This safeguard
        affects only the optimization step. For b = 1 the slope is exact.
        """
        rates = self._sample @ flat.T.contiguous()
        powers = self._powers[:, None]
        slope = powers * rates.clamp_min(1e-6).pow(powers - 1.0)
        adjoint = (score * self.kL).T.contiguous()
        if self._pool_t is not None:
            adjoint = self._pool_t @ adjoint
        return (self._sample_t @ (adjoint * slope)).T.contiguous()
