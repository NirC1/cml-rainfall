"""End-to-end contracts for the local fit with calibrated rain attenuation."""

import numpy as np
import pytest
import torch
from scipy.ndimage import shift

from cml_rainfall import AttenuationOperator, FitBudget, LocalRainEstimator, NonlinearRainEstimator

BUDGET = FitBudget(anchor_steps=18, physical_steps=12, snapshot_steps=16, block=8)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def geometry(b=(0.77, 1.0, 1.22, 1.07)):
    axis = np.arange(30) + 0.5
    return AttenuationOperator(
        [[[1, 7], [26, 23]], [[27, 12], [5, 22]], [[17, 28], [17, 0.5]], [[3, 19], [27, 19]]],
        a=[0.07, 0.1, 0.13, 0.22],
        b=b,
        x_km=axis,
        y_km=axis,
    )


def wet_and_dry(op):
    y, x = np.mgrid[:30, :30]
    fields = np.stack(
        [
            10 * np.exp(-((x - 17 - j) ** 2 + (y - 15 + 0.5 * j) ** 2) / 21.0)
            for j in (-3, -2, -1, 0)
        ]
    )
    return np.stack([op.predict_db(fields), np.zeros((4, 4))])


def solve(est, db, mode):
    if mode == "spatial":
        return est.fit_current(db[:, -1])
    return est.fit(db, mode=mode)


@pytest.mark.parametrize("mode", ["spatial", "stationary", "moving"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_actual_db_objective_and_forecast(mode, device):
    op = geometry()
    sigma = op.kL * op.b * 0.4
    fit = NonlinearRainEstimator(op, observation_sd_db=sigma, device=device, budget=BUDGET)
    readings = wet_and_dry(op)
    result = solve(fit, readings, mode)
    diag = result.diagnostics
    assert result.forecast_mm_h.shape == (2, 7, 30, 30)
    assert np.isfinite(result.forecast_mm_h).all() and result.forecast_mm_h.min() >= 0
    np.testing.assert_array_equal(result.current_mm_h, result.forecast_mm_h[:, 0])
    # Each future interval contributes five minutes at its own predicted rate.
    expected_mm = sum(result.forecast_mm_h[:, i] * (5 / 60) for i in range(1, 7))
    assert result.forecast_depth_mm.shape == (2, 30, 30)
    assert not result.forecast_depth_mm.flags.writeable
    np.testing.assert_allclose(result.forecast_depth_mm, expected_mm, atol=1e-14)
    if mode == "spatial":
        np.testing.assert_allclose(result.forecast_depth_mm, 0.5 * result.current_mm_h)

    np.testing.assert_array_equal(result.forecast_mm_h[1], 0.0)
    assert result.current_mm_h[0].max() > 0
    target = readings[:, -1:] if mode == "spatial" else readings
    errors = (op.predict_db(result.fields_mm_h) - target) / sigma
    mse = np.mean(errors**2, axis=(1, 2))
    if mode == "spatial":
        trace = diag["loss_trace"]
        observation = trace[:, -1]
    else:
        trace = diag["physical_loss"]
        observation = diag["objective_parts"][:, -1, 0]
        np.testing.assert_allclose(trace[:, -1], diag["objective_parts"][:, -1].sum(axis=1))
        anchors = diag["anchor_losses_by_start"]
        np.testing.assert_array_equal(diag["selected_start"], anchors[:, :, -1].argmin(axis=1))
        assert np.all(np.diff(anchors, axis=-1) <= 1e-12)
        assert anchors[0, :, -1].min() < anchors[0, :, 0].min()
    np.testing.assert_allclose(mse, observation, rtol=1e-10, atol=1e-12)
    assert np.all(np.diff(trace, axis=-1) <= 1e-12)
    assert trace[0, -1] < trace[0, 0]
    if mode != "moving":
        np.testing.assert_array_equal(result.motion_per_5min[:, :2], 0)


@pytest.mark.parametrize("mode", ["spatial", "stationary", "moving"])
def test_unit_exponents_match_weighted_path_fit(mode):
    op = geometry(b=1)
    db = wet_and_dry(op)
    db[0, 0, 0] = -0.2
    sigma = np.array([0.25, 0.5, 1.0, 0.5])
    physical = NonlinearRainEstimator(op, observation_sd_db=op.kL * sigma, budget=BUDGET)
    linear = LocalRainEstimator(
        op.H, x_km=op.x_km, y_km=op.y_km, observation_sd_mm_h=sigma, budget=BUDGET
    )
    a = solve(physical, db, mode)
    b = solve(linear, db / op.kL, mode)
    np.testing.assert_allclose(a.motion_per_5min, b.motion_per_5min, atol=2e-10)
    np.testing.assert_allclose(a.full_forecast_mm_h, b.full_forecast_mm_h, atol=2e-10)


def test_mean_power_control_affects_both_stages_and_batched_windows_are_independent():
    op = geometry()
    db = wet_and_dry(op)
    db[1] = db[0, ::-1] * 0.37
    db[1, 0, 1] = -0.2
    before = db.copy()
    args = dict(observation_sd_db=op.kL * 0.5, budget=BUDGET)
    est = NonlinearRainEstimator(op, **args)
    result = est.fit(db)
    single = est.fit(db[1])
    control = NonlinearRainEstimator(op, mean_power=True, **args).fit(db)
    np.testing.assert_array_equal(db, before)
    np.testing.assert_allclose(result.forecast_mm_h[1], single.forecast_mm_h[0], atol=1e-9)
    assert not np.allclose(result.diagnostics["anchor_loss"], control.diagnostics["anchor_loss"])
    assert not np.allclose(result.current_mm_h, control.current_mm_h)
    means = (op.H @ control.fields_mm_h.reshape(-1, 900).T).T.reshape(db.shape)
    err = (op.kL * means**op.b - db) / args["observation_sd_db"]
    np.testing.assert_allclose(
        np.mean(err**2, axis=(1, 2)), control.diagnostics["objective_parts"][:, -1, 0]
    )


@pytest.mark.parametrize("bad", [0, -1, [1, 1], np.inf, np.nan, True])
def test_sd_validation(bad):
    with pytest.raises(ValueError):
        NonlinearRainEstimator(geometry(), observation_sd_db=bad)


def test_rejects_invalid_inputs_and_unit_mixups():
    op = geometry()
    with pytest.raises(TypeError):
        NonlinearRainEstimator(op.H, observation_sd_db=0.1)
    with pytest.raises(TypeError):
        NonlinearRainEstimator(op, observation_sd_mm_h=0.1)
    with pytest.raises(ValueError):
        NonlinearRainEstimator(op, observation_sd_db=0.1, mean_power="false")
    est = NonlinearRainEstimator(op, observation_sd_db=0.1)
    with pytest.raises(TypeError):
        est.fit(history_mm_h=np.ones((4, 4)))
    for invalid in [np.zeros((3, 4)), np.full((4, 4), np.nan), np.ma.masked_all((4, 4))]:
        with pytest.raises(ValueError):
            est.fit(invalid)


def test_forecast_matches_independent_padded_transport():
    """Propagate every step before cropping and independently integrate the depth."""
    op = geometry()
    estimator = NonlinearRainEstimator(op, observation_sd_db=0.08, budget=BUDGET)
    fit = estimator.fit(wet_and_dry(op)[0])
    dx, dy, log_gain = fit.motion_per_5min[0]
    grid = fit.full_fields_mm_h[0, -1]
    depth = np.zeros_like(fit.current_mm_h[0])
    for lead in range(1, 7):
        # scipy.ndimage uses row, column order and keeps the six-node halo.
        grid = shift(grid, (dy, dx), order=1, mode="grid-constant", cval=0.0) * np.exp(log_gain)
        rate = grid[6:-6, 6:-6]
        np.testing.assert_allclose(fit.forecast_mm_h[0, lead], rate, atol=1e-12, rtol=1e-12)
        depth += rate * (5 / 60)
    np.testing.assert_allclose(fit.forecast_depth_mm[0], depth, atol=1e-12, rtol=1e-12)
