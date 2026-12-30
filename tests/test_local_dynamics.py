"""Regression tests for the standalone local CML fitting entry points."""

import inspect

import numpy as np
import pytest
import torch
from scipy import sparse

from cml_rainfall import FitBudget, LocalRainEstimator, _numerics, _solver
from cml_rainfall._geometry import integrated_bilinear_operator


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def problem():
    axis = np.arange(30, dtype=np.float64) + 0.5
    endpoints = np.asarray(
        [
            [[2.0, 5.0], [26.0, 23.0]],
            [[1.0, 24.0], [29.0, 7.0]],
            [[15.0, 1.0], [15.0, 29.0]],
            [[1.0, 15.0], [29.0, 15.0]],
        ]
    )
    H = integrated_bilinear_operator(endpoints, axis, axis)
    xx, yy = np.meshgrid(axis, axis)
    fields = np.asarray(
        [
            3 * np.exp(-((xx - 12 - 0.2 * time) ** 2 + (yy - 15 + 0.15 * time) ** 2) / 14)
            for time in (-3, -2, -1, 0)
        ]
    )
    readings = (H @ fields.reshape(4, 900).T).T
    readings = np.stack((readings, readings * 0.6 - 0.1))
    return H, axis, readings


def estimator(problem, **kwargs):
    H, axis, _ = problem
    return LocalRainEstimator(H, x_km=axis, y_km=axis, budget=FitBudget(40, 40, 40, 40), **kwargs)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA device unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize("mode", ["moving", "stationary", "spatial"])
def test_normal_entry_shapes_positivity_and_forecast(problem, device, mode):
    model = estimator(problem, device=device, observation_sd_mm_h=0.5)
    history = problem[2].copy()
    before = history.copy()
    fit = model.fit_current(history[:, -1]) if mode == "spatial" else model.fit(history, mode=mode)
    frames = 1 if mode == "spatial" else 4
    assert fit.fields_mm_h.shape == (2, frames, 30, 30)
    assert fit.full_fields_mm_h.shape == fit.latent.shape == (2, frames, 42, 42)
    assert fit.forecast_mm_h.shape == (2, 7, 30, 30)
    assert fit.full_forecast_mm_h.shape == (2, 7, 42, 42)
    assert fit.motion_per_5min.shape == (2, 3)
    np.testing.assert_array_equal(fit.horizons_minutes, np.arange(0, 31, 5))
    np.testing.assert_array_equal(fit.fields_mm_h, fit.full_fields_mm_h[..., 6:36, 6:36])
    np.testing.assert_array_equal(fit.forecast_mm_h[:, 0], fit.current_mm_h)
    np.testing.assert_array_equal(fit.velocity_km_h, fit.motion_per_5min[:, :2] * 12)
    assert fit.fields_mm_h.min() >= 0 and fit.forecast_mm_h.min() >= 0
    assert np.isfinite(fit.full_forecast_mm_h).all()
    assert fit.forecast_mm_h.dtype == np.float64
    np.testing.assert_array_equal(history, before)
    assert not fit.fields_mm_h.flags.writeable
    assert not fit.current_mm_h.flags.writeable
    assert not fit.diagnostics["elapsed_seconds"].flags.writeable
    if mode == "spatial":
        np.testing.assert_array_equal(fit.motion_per_5min, 0.0)
        np.testing.assert_array_equal(
            fit.forecast_mm_h, np.repeat(fit.current_mm_h[:, None], 7, axis=1)
        )
        assert fit.anchor_latent is None and fit.initial_latent is None
        losses = fit.diagnostics["loss_trace"]
    else:
        assert fit.anchor_latent.shape == (2, 54, 54)
        assert fit.initial_latent.shape == (2, 4, 42, 42)
        np.testing.assert_array_equal(fit.diagnostics["anchor_start_count"], 3)
        losses = fit.diagnostics["physical_loss"]
        if mode == "stationary":
            np.testing.assert_array_equal(fit.motion_per_5min[:, :2], 0.0)
    assert np.all(np.diff(losses, axis=-1) <= 1e-12)


def test_single_window_and_dense_sparse_entry_match(problem):
    H, axis, history = problem
    settings = dict(
        x_km=axis,
        y_km=axis,
        observation_sd_mm_h=np.asarray([0.2, 0.4, 0.6, 0.8]),
        budget=FitBudget(40, 40, 40),
    )
    first = LocalRainEstimator(H, **settings).fit(history[0])
    second = LocalRainEstimator(H.toarray(), **settings).fit(history[0:1])
    np.testing.assert_array_equal(first.full_forecast_mm_h, second.full_forecast_mm_h)
    assert first.fields_mm_h.shape == (1, 4, 30, 30)


def test_default_budgets_and_all_zero_history(problem):
    H, axis, history = problem
    model = LocalRainEstimator(H, x_km=axis, y_km=axis)
    result = model.fit(np.zeros_like(history[:1]))
    assert model.budget == FitBudget(640, 320, 960, 40)
    np.testing.assert_array_equal(result.full_forecast_mm_h, 0.0)
    np.testing.assert_array_equal(result.diagnostics["anchor_state_updates_per_start"], 640)
    np.testing.assert_array_equal(result.diagnostics["physical_state_updates"], 320)
    assert result.diagnostics["anchor_losses_by_start"].shape == (1, 3, 17)
    assert result.diagnostics["physical_loss"].shape == (1, 9)


def test_fixed_initializer_and_motion_start_provenance(problem):
    H, _, readings = problem
    first = estimator(problem, observation_sd_mm_h=0.2)
    second = estimator(problem, observation_sd_mm_h=0.8)
    initial = _solver.AnchorSolver(
        H, readings, first.observation_sd_mm_h, first._norm_squared, "cpu"
    )
    other = _solver.AnchorSolver(
        H, readings, second.observation_sd_mm_h, second._norm_squared, "cpu"
    )
    np.testing.assert_array_equal(initial.z0.numpy(), other.z0.numpy())
    np.testing.assert_array_equal(
        _solver.MOTION_STARTS_PER_5MIN,
        [
            [0.0, 0.0, 0.0],
            [0.2140504879319293, 0.3356626722959981, 0.0],
            [-0.2140504879319293, -0.3356626722959981, 0.0],
        ],
    )
    np.testing.assert_array_equal(
        _solver.STATIONARY_STARTS_PER_5MIN, [[0.0, 0.0, -0.06], [0.0, 0.0, 0.0], [0.0, 0.0, 0.06]]
    )
    np.testing.assert_array_equal(initial.times.numpy(), [-3.0, -2.0, -1.0, 0.0])


def test_transport_uses_kilometres_and_log_gain_per_five_minutes():
    current = np.zeros((1, 42, 42), dtype=np.float64)
    current[0, 20, 20] = 2.0
    motion = np.asarray([[1.0, 0.0, 0.05]])
    result = _numerics.rollout(current.reshape(1, -1), motion, "cpu").reshape(1, 7, 42, 42)
    for lead in range(7):
        expected = np.zeros((42, 42))
        expected[20, 20 + lead] = 2 * np.exp(0.05 * lead)
        np.testing.assert_allclose(result[0, lead], expected, rtol=0.0, atol=1e-14)


def test_spatial_loss_and_gradient_use_supplied_scales(problem):
    H, _, readings = problem
    scales = np.asarray([0.2, 0.4, 0.6, 0.8])
    model = estimator(problem, observation_sd_mm_h=scales)
    solver = _solver.SpatialSolver(H, readings[:, -1], scales, model._norm_squared, "cpu")
    latent = solver.z0 + 0.1
    fields = _numerics.apply_separable(latent, solver.kernel)
    predicted = (H @ fields[:, 6:36, 6:36].numpy().reshape(2, 900).T).T
    expected = np.square((predicted - readings[:, -1]) / scales).mean(axis=1)
    np.testing.assert_allclose(solver.objective(latent).numpy(), expected, rtol=0.0, atol=1e-14)
    direction = torch.from_numpy(np.random.default_rng(71).normal(size=latent.shape))
    gradient = solver.objective(latent, gradient=True)
    step = 1e-5
    difference = (
        solver.objective(latent + step * direction) - solver.objective(latent - step * direction)
    ) / (2 * step)
    np.testing.assert_allclose(
        (gradient * direction).sum(dim=(1, 2)).numpy(), difference.numpy(), rtol=1e-6, atol=1e-9
    )


@pytest.mark.parametrize(
    "history",
    [
        np.zeros((5, 4)),
        np.zeros((3, 4)),
        np.zeros((0, 4, 4)),
        np.full((4, 4), np.nan),
        np.zeros((4, 4), dtype=complex),
        np.zeros((4, 4), dtype=bool),
        np.ma.array(np.zeros((4, 4)), mask=False),
    ],
)
def test_history_validation_rejects_wrong_or_incomplete_frames(problem, history):
    with pytest.raises(ValueError):
        estimator(problem).fit(history)


@pytest.mark.parametrize(
    "scale", [0.0, -1.0, np.nan, np.inf, True, "0.2", np.ones(3), np.ones((1, 4))]
)
def test_scale_validation(problem, scale):
    with pytest.raises(ValueError):
        estimator(problem, observation_sd_mm_h=scale)


def test_scales_have_no_extra_floor(problem):
    scale = np.asarray([0.001, 0.01, 0.1, 1.0])
    model = estimator(problem, observation_sd_mm_h=scale)
    np.testing.assert_array_equal(model.observation_sd_mm_h, scale)


@pytest.mark.parametrize("shape,spacing", [((29,), 1.0), ((30,), 2.0), ((31,), 1.0)])
def test_unsupported_sampling_grid_is_rejected(problem, shape, spacing):
    H, axis, _ = problem
    with pytest.raises(ValueError, match="sampling points"):
        LocalRainEstimator(H, x_km=np.arange(shape[0]) * spacing, y_km=axis)


@pytest.mark.parametrize(
    "matrix",
    [
        np.zeros((0, 900)),
        np.zeros((2, 899)),
        np.zeros((2, 900)),
        np.ones((2, 900)),
        sparse.csr_matrix(np.eye(2, 900) * -1),
        np.full((2, 900), np.nan),
    ],
)
def test_operator_validation(problem, matrix):
    axis = problem[1]
    with pytest.raises(ValueError):
        LocalRainEstimator(matrix, x_km=axis, y_km=axis)


@pytest.mark.parametrize(
    "options",
    [dict(anchor_steps=-1), dict(physical_steps=True), dict(snapshot_steps=1.5), dict(block=0)],
)
def test_budget_validation(options):
    with pytest.raises(ValueError):
        FitBudget(**options)


def test_causal_signature_and_invalid_mode(problem):
    assert list(inspect.signature(LocalRainEstimator.fit).parameters) == [
        "self",
        "history_mm_h",
        "mode",
    ]
    with pytest.raises(ValueError, match="mode"):
        estimator(problem).fit(problem[2], mode="future")


def test_inputs_and_operator_are_detached(problem):
    H, axis, history = problem
    matrix = H.copy()
    model = LocalRainEstimator(matrix, x_km=axis, y_km=axis, budget=FitBudget(0, 0, 0))
    first = model.fit(history[:1])
    matrix.data[:] = 0.0
    second = model.fit(history[:1])
    np.testing.assert_array_equal(first.forecast_mm_h, second.forecast_mm_h)
    with pytest.raises(ValueError):
        first.current_mm_h[:] = 1.0
