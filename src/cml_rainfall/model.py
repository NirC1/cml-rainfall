"""Four-frame local rain reconstruction from path-average rates or rain attenuation."""

from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter
from types import MappingProxyType

import numpy as np
from scipy import sparse


def _snapshot(values):
    result = np.array(values, copy=True)
    result.setflags(write=False)
    return result


def _numeric(values, name):
    if np.ma.isMaskedArray(values):
        raise ValueError(f"{name} must contain complete unmasked values")
    result = np.asarray(values)
    if result.dtype.kind not in "fiu" or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite real numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        converted = np.asarray(result, dtype=np.float64)
    if not np.isfinite(converted).all():
        raise ValueError(f"{name} exceeds the float64 fitting range")
    return converted


def _axis(values, name):
    result = _numeric(values, name)
    if result.shape != (30,) or not np.allclose(np.diff(result), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError(
            f"{name} must have 30 increasing sampling points spaced exactly one kilometre apart"
        )
    return _snapshot(result)


@dataclass(frozen=True)
class FitBudget:
    """Declared finite state-update budgets, with one motion update per anchor block."""

    anchor_steps: int = 640
    physical_steps: int = 320
    snapshot_steps: int = 960
    block: int = 40

    def __post_init__(self):
        for name in ("anchor_steps", "physical_steps", "snapshot_steps", "block"):
            value = getattr(self, name)
            minimum = 1 if name == "block" else 0
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer of at least {minimum}")


@dataclass(frozen=True)
class LocalRainFit:
    """Read-only float64 snapshots with an explicit leading window axis.

    fields_mm_h has shape (windows, frames, 30, 30). full_fields_mm_h and
    latent retain the six-point halo, with shape (windows, frames, 42, 42).
    motion_per_5min columns are dx_km, dy_km and dimensionless log gain.
    Forecasts have shape (windows, 7, 30, 30), at horizons_minutes 0..30.
    A spatial fit has one frame, zero motion and constant forecasts.
    """

    mode: str
    fields_mm_h: np.ndarray
    full_fields_mm_h: np.ndarray
    latent: np.ndarray
    anchor_latent: np.ndarray | None
    initial_latent: np.ndarray | None
    motion_per_5min: np.ndarray
    horizons_minutes: np.ndarray
    forecast_mm_h: np.ndarray
    full_forecast_mm_h: np.ndarray
    diagnostics: Mapping[str, np.ndarray]

    @property
    def current_mm_h(self):
        return self.fields_mm_h[:, -1]

    @property
    def forecast_depth_mm(self) -> np.ndarray:
        """Total rainfall in the next 30 minutes, shaped (windows, 30, 30).

        Index zero describes the last observed interval. The six subsequent
        rates each represent five minutes, or one twelfth of an hour.
        """
        return _snapshot(self.forecast_mm_h[:, 1:].sum(axis=1) / 12.0)

    @property
    def velocity_km_h(self):
        return _snapshot(self.motion_per_5min[:, :2] * 12)

    @property
    def log_gain_per_5min(self):
        return self.motion_per_5min[:, 2]


class _Estimator:
    """Shared staged optimization. The step scale is expressed in rain units."""

    def __init__(self, H, *, x_km, y_km, step_sd_mm_h, device="cpu", budget=None):
        self.x_km, self.y_km = _axis(x_km, "x_km"), _axis(y_km, "y_km")
        if np.ma.isMaskedArray(H):
            raise ValueError("H must contain complete unmasked path-average weights")
        if not sparse.issparse(H):
            H = _numeric(H, "H")
            if H.ndim != 2:
                raise ValueError("H must have shape (links, 900)")
        elif H.dtype.kind not in "fiu":
            raise ValueError("H must contain finite real numbers")
        matrix = sparse.csr_matrix(H, dtype=np.float64, copy=True)
        if (
            matrix.shape[0] < 1
            or matrix.shape[1] != 900
            or not np.isfinite(matrix.data).all()
            or np.any(matrix.data < 0.0)
            or not np.allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1.0, rtol=0.0, atol=1e-10)
        ):
            raise ValueError(
                "H must have 900 columns and finite nonnegative path-average rows summing to one"
            )
        scales = _numeric(step_sd_mm_h, "step_sd_mm_h")
        if scales.ndim == 0:
            scales = np.full(matrix.shape[0], scales.item(), dtype=np.float64)
        if scales.shape != (matrix.shape[0],) or np.any(scales <= 0.0):
            raise ValueError("Supply one positive observation SD or one positive SD per row of H")
        if budget is None:
            budget = FitBudget()
        if not isinstance(budget, FitBudget):
            raise TypeError("budget must be a FitBudget")
        try:
            import torch

            from . import _numerics, _solver
        except ImportError as error:
            raise ImportError(
                "Rain estimation requires PyTorch. Install cml-rainfall with its dependencies."
            ) from error
        try:
            selected_device = torch.device(device)
        except (TypeError, RuntimeError) as error:
            raise ValueError("device must identify a CPU or CUDA device") from error
        if selected_device.type not in ("cpu", "cuda"):
            raise ValueError("device must identify a CPU or CUDA device")
        if selected_device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("The requested CUDA device is unavailable")
            if (
                selected_device.index is not None
                and selected_device.index >= torch.cuda.device_count()
            ):
                raise ValueError("The requested CUDA device index is unavailable")
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            weighted = matrix.toarray() / scales[:, None]
        if not np.isfinite(weighted).all():
            raise ValueError("Observation SDs must produce finite weighted path-average weights")
        with np.errstate(over="ignore", invalid="ignore"):
            norm_squared = float(np.linalg.norm(weighted, 2) ** 2)
        if not np.isfinite(norm_squared) or norm_squared <= 0.0:
            raise ValueError(
                "Observation SDs must produce a positive finite weighted-operator norm"
            )
        self._H = matrix
        self._scales = _snapshot(scales)
        self._readout = None
        self.budget = budget
        self.device = selected_device
        self._norm_squared = norm_squared
        self._torch, self._numerics, self._solver = torch, _numerics, _solver

    def _readings(self, values, *, history, unit):
        readings = _numeric(values, ("history_" if history else "readings_") + unit)
        expected = (4, self._H.shape[0]) if history else (self._H.shape[0],)
        unbatched_dimensions = len(expected)
        if readings.ndim == unbatched_dimensions:
            readings = readings[None]
        if (
            readings.ndim != unbatched_dimensions + 1
            or readings.shape[1:] != expected
            or not len(readings)
        ):
            raise ValueError(
                f"Readings must have shape {expected} or (windows, {', '.join(map(str, expected))})"
            )
        return np.array(readings, dtype=np.float64, copy=True, order="C")

    def _synchronize(self):
        if self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)

    def _result(self, mode, fields, latent, motion, forecast, diagnostics, anchor=None, warm=None):
        size, frames = fields.shape[:2]
        full = fields.reshape(size, frames, 42, 42)
        future = forecast.reshape(size, 7, 42, 42)
        values = [full, latent, motion, future, *diagnostics.values()]
        if anchor is not None:
            values.extend((anchor, warm))
        if not all(np.isfinite(value).all() for value in values):
            raise FloatingPointError("Local fitting produced nonfinite values")
        result = LocalRainFit(
            mode=mode,
            fields_mm_h=_snapshot(self._numerics.crop(full)),
            full_fields_mm_h=_snapshot(full),
            latent=_snapshot(latent.reshape(size, frames, 42, 42)),
            anchor_latent=None if anchor is None else _snapshot(anchor),
            initial_latent=None if warm is None else _snapshot(warm),
            motion_per_5min=_snapshot(motion),
            horizons_minutes=_snapshot(np.arange(0, 31, 5, dtype=np.int64)),
            forecast_mm_h=_snapshot(self._numerics.crop(future)),
            full_forecast_mm_h=_snapshot(future),
            diagnostics=MappingProxyType(
                {name: _snapshot(value) for name, value in diagnostics.items()}
            ),
        )
        return result

    def _fit(self, readings, mode, initial_rates=None):
        if mode not in ("moving", "stationary"):
            raise ValueError("mode must be 'moving' or 'stationary'")
        self._synchronize()
        started = perf_counter()
        torch = self._torch
        with torch.no_grad():
            anchor = self._solver.AnchorSolver(
                self._H,
                readings,
                self._scales,
                self._norm_squared,
                self.device,
                stationary=mode == "stationary",
                readout=self._readout,
                initial_rates=initial_rates,
            )
            starts = (
                self._solver.MOTION_STARTS_PER_5MIN
                if mode == "moving"
                else self._solver.STATIONARY_STARTS_PER_5MIN
            )
            fits = [
                anchor.fit(start, self.budget.anchor_steps, block=self.budget.block)
                for start in starts
            ]
            losses = np.stack([fit["loss_trace"] for fit in fits], axis=1)
            selected = losses[..., -1].argmin(axis=1)
            rows = np.arange(len(readings))
            latent = np.stack([fit["latent"] for fit in fits], axis=1)[rows, selected]
            motion_by_start = np.stack([fit["motion"] for fit in fits], axis=1)
            motion = motion_by_start[rows, selected]
            warm = self._numerics.warm_trajectory(latent, motion)
            physical = self._solver.PhysicalSolver(
                self._H,
                readings,
                self._scales,
                self._norm_squared,
                self.device,
                readout=self._readout,
            )
            state = physical.fit(motion, warm, self.budget.physical_steps, block=self.budget.block)
            forecast = self._numerics.rollout(state["fields"][:, -1], motion, self.device)
        self._synchronize()
        diagnostics = dict(
            anchor_loss=losses[rows, selected],
            anchor_losses_by_start=losses,
            selected_start=selected,
            motion_by_start=motion_by_start,
            physical_loss=state["loss_trace"],
            objective_parts=state["objective_parts"],
            projected_state_gradient_rms=state["projected_state_gradient_rms"],
            anchor_state_updates_per_start=np.full(
                len(readings), self.budget.anchor_steps, dtype=np.int64
            ),
            anchor_start_count=np.full(len(readings), 3, dtype=np.int64),
            physical_state_updates=np.full(
                len(readings), self.budget.physical_steps, dtype=np.int64
            ),
            elapsed_seconds=np.full(len(readings), perf_counter() - started),
        )
        return self._result(
            mode, state["fields"], state["latent"], motion, forecast, diagnostics, latent, warm
        )

    def _fit_current(self, readings, initial_rates=None):
        self._synchronize()
        started = perf_counter()
        with self._torch.no_grad():
            spatial = self._solver.SpatialSolver(
                self._H,
                readings,
                self._scales,
                self._norm_squared,
                self.device,
                readout=self._readout,
                initial_rates=initial_rates,
            )
            fitted = spatial.fit(self.budget.snapshot_steps, block=self.budget.block)
        self._synchronize()
        fields = fitted["fields"][:, None]
        forecast = np.repeat(fields, 7, axis=1)
        motion = np.zeros((len(readings), 3), dtype=np.float64)
        diagnostics = dict(
            loss_trace=fitted["loss_trace"],
            projected_state_gradient_rms=fitted["projected_state_gradient_rms"],
            spatial_state_updates=np.full(
                len(readings), self.budget.snapshot_steps, dtype=np.int64
            ),
            elapsed_seconds=np.full(len(readings), perf_counter() - started),
        )
        return self._result(
            "spatial", fields, fitted["latent"][:, None], motion, forecast, diagnostics
        )


class LocalRainEstimator(_Estimator):
    """Fit a local translation/gain law and positive Gaussian-synthesized fields.

    H has shape (links, 900). Its nonnegative rows are path-average weights
    on the supplied 30-by-30 one-kilometre sampling grid, flattened with x
    fastest. Both observations and reconstructed rain are in mm/h.

    observation_sd_mm_h is a supplied positive scalar or one SD per row.
    Its default .2 is a working scale. The initializer always uses its
    original fixed .20 SD. Gaussian synthesis width is 1.25 km and the
    physical transition-defect SD is .85 mm/h. Every call fits independently.
    """

    def __init__(self, H, *, x_km, y_km, observation_sd_mm_h=0.2, device="cpu", budget=None):
        super().__init__(
            H, x_km=x_km, y_km=y_km, step_sd_mm_h=observation_sd_mm_h, device=device, budget=budget
        )
        self.observation_sd_mm_h = self._scales

    def fit(self, history_mm_h, *, mode="moving"):
        """Use exactly four completed five-minute path-average frames, oldest first.

        Each state represents one supplied interval. The final state is the
        current trailing-five-minute field. Future fields apply the same
        fitted transport at five-minute steps. mode='stationary' fixes both
        displacement components to zero and fits gain from the same history.
        """
        return self._fit(self._readings(history_mm_h, history=True, unit="mm_h"), mode)

    def fit_current(self, readings_mm_h):
        """Current-only positive Gaussian spatial control, with 960 default updates."""
        return self._fit_current(self._readings(readings_mm_h, history=False, unit="mm_h"))


class NonlinearRainEstimator(_Estimator):
    """Fit positive rain fields and motion directly to rain attenuation in dB.

    Supply an AttenuationOperator and one positive working attenuation SD
    per link (or a common scalar). The full path integral is used by default.
    mean_power=True is a comparison model assuming uniform rain along a link.
    Fields, motion and forecasts use the same units as LocalRainEstimator.
    """

    def __init__(self, operator, *, observation_sd_db, device="cpu", budget=None, mean_power=False):
        from .attenuation import AttenuationOperator, _per_link

        if not isinstance(operator, AttenuationOperator):
            raise TypeError("operator must be an AttenuationOperator")
        if not isinstance(mean_power, (bool, np.bool_)):
            raise ValueError("mean_power must be boolean")
        self.mean_power = bool(mean_power)
        self.observation_sd_db = _per_link(observation_sd_db, len(operator.b), "observation_sd_db")
        self._kL = _snapshot(operator.kL)
        self._b = _snapshot(operator.b)
        # Local slope at 1 mm/h sets an initial step, never the attenuation residual.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            step_scale = self.observation_sd_db / (self._kL * self._b)
        super().__init__(
            operator.H,
            x_km=operator.x_km,
            y_km=operator.y_km,
            step_sd_mm_h=step_scale,
            device=device,
            budget=budget,
        )
        if not np.all(self._b == 1.0):
            self._readout = operator.on_device(self.device, mean_power=self.mean_power)
            self._scales = self.observation_sd_db

    def _prepare(self, values, *, history):
        db = self._readings(values, history=history, unit="db")
        with np.errstate(over="raise", invalid="raise"):
            rates = np.sign(db) * (np.abs(db) / self._kL) ** (1.0 / self._b)
        # When every b is one, dividing dB and its SD by aL is exact.
        # Otherwise the signed inverse is used for the GP initialization only.
        return (rates if self._readout is None else db), rates

    def fit(self, history_db, *, mode="moving"):
        """Fit four complete five-minute rain attenuation frames, oldest first.

        history_db is (4, links) or (windows, 4, links). Use calibrated rain
        attenuation, including signed errors. Remove non-rain losses upstream.
        Set mode="stationary" to constrain both displacements to zero.
        """
        readings, rates = self._prepare(history_db, history=True)
        return self._fit(readings, mode, rates)

    def fit_current(self, readings_db):
        """Fit the last frame alone, shaped (links,) or (windows, links)."""
        readings, rates = self._prepare(readings_db, history=False)
        return self._fit_current(readings, rates)
