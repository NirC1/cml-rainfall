"""Physical attenuation, quadrature and transposed-Jacobian checks."""

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.interpolate import RegularGridInterpolator

from cml_rainfall.attenuation import AttenuationOperator

X = np.arange(30) + 0.5
Y = np.arange(30) - 2.5
PATHS = np.array(
    [
        [[1.0, 2.0], [26.2, 5.8]],
        [[30.3, 22.8], [-1.2, -3.0]],
        [[15.5, -1.0], [15.5, 28.0]],
    ]
)


def make_operator(**changes):
    options = dict(endpoints_km=PATHS, x_km=X, y_km=Y, a=[0.1, 0.2, 0.3], b=[0.83, 1.0, 1.16])
    return AttenuationOperator(**{**options, **changes})


def test_constant_field_length_override_batches_and_detachment():
    endpoints = PATHS.copy()
    lengths = np.array([12.0, 17.0, 4.0])
    op = make_operator(endpoints_km=endpoints, length_km=lengths)
    lengths[:] = endpoints[:] = 0.0
    np.testing.assert_array_equal(op.endpoints_km, PATHS)
    np.testing.assert_allclose(op.kL, [1.2, 3.4, 1.2])
    rates = np.array([[0.0, 3.0], [2.0, 9.0]])
    fields = np.broadcast_to(rates[..., None, None], (2, 2, 30, 30))
    expected = op.kL * rates[..., None] ** op.b
    np.testing.assert_allclose(op.predict_db(fields), expected, rtol=1e-13)
    np.testing.assert_allclose(op.predict_db(fields.reshape(2, 2, 900)), expected, rtol=1e-13)
    np.testing.assert_array_equal(op.predict_db(fields[0, 0]), np.zeros(3))
    assert op.H.shape == (3, 900)
    assert not op.b.flags.writeable


def test_power_after_interpolation_before_integration():
    # On a single cell with nodal rates 0 and 3, mean(r^2) = 3.
    # Squaring the path mean gives 2.25, interpolating squared nodes gives 4.5.
    op = make_operator(endpoints_km=[[[0.5, 1.0], [1.5, 1.0]]], a=1.0, b=2.0, order=2)
    field = np.zeros((30, 30))
    field[:, 1] = 3.0
    np.testing.assert_allclose(op.predict_db(field), [3.0], atol=1e-14)
    np.testing.assert_allclose(op.H @ field.ravel(), [1.5], atol=1e-14)


def test_noninteger_powers_and_clamping_against_adaptive_integration():
    op = make_operator(order=16)
    field = np.random.default_rng(31).uniform(0.5, 4.0, size=(30, 30))
    observed = op.predict_db(field.ravel())
    interpolate = RegularGridInterpolator((Y, X), field)
    for i, (start, end) in enumerate(PATHS):
        delta = end - start

        def specific(t, start=start, delta=delta, i=i):
            x, y = start + delta * t
            xy = [[np.clip(y, Y[0], Y[-1]), np.clip(x, X[0], X[-1])]]
            return op.a[i] * interpolate(xy)[0] ** op.b[i]

        knots = [
            float((v - start[j]) / delta[j])
            for j, axis in enumerate((X, Y))
            if delta[j]
            for v in axis
            if min(start[j], end[j]) < v < max(start[j], end[j])
        ]
        integral, _ = quad(specific, 0.0, 1.0, points=knots, limit=150, epsabs=1e-12)
        np.testing.assert_allclose(observed[i], integral * np.linalg.norm(delta), rtol=2e-12)
    reverse = make_operator(endpoints_km=PATHS[:, ::-1], order=16)
    np.testing.assert_allclose(reverse.predict_db(field), observed, rtol=2e-13)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


@pytest.mark.parametrize("mean_power", [False, True])
def test_device_forward_and_directional_derivative(device, mean_power):

    op = make_operator()
    compiled = op.on_device(device, mean_power=mean_power)
    rng = np.random.default_rng(82)
    fields = rng.uniform(0.2, 3.0, (4, 900))
    direction = rng.normal(size=fields.shape)
    score = rng.normal(size=(4, 3))

    def forward(values):
        if mean_power:
            return op.kL * (op.H @ values.T).T ** op.b
        return op.predict_db(values)

    with torch.no_grad():
        flat = torch.as_tensor(fields, device=device)
        predicted = compiled.predict(flat)
        gradient = compiled.vjp(flat, torch.as_tensor(score, device=device))
    assert gradient.shape == flat.shape and gradient.dtype == torch.float64
    np.testing.assert_allclose(predicted.cpu().numpy(), forward(fields), rtol=1e-13)
    eps = 1e-5
    derivative = (forward(fields + eps * direction) - forward(fields - eps * direction)) / (2 * eps)
    np.testing.assert_allclose(
        (gradient.cpu().numpy() * direction).sum(axis=1),
        (score * derivative).sum(axis=1),
        atol=2e-9,
        rtol=2e-8,
    )


@pytest.mark.parametrize("mean_power", [False, True])
def test_dry_forward_and_finite_slope_convention(device, mean_power):

    op = make_operator()
    compiled = op.on_device(device, mean_power=mean_power)
    flat = torch.zeros((3, 900), dtype=torch.float64, device=device)
    score = torch.eye(3, dtype=torch.float64, device=device)
    np.testing.assert_array_equal(compiled.predict(flat).cpu().numpy(), np.zeros((3, 3)))
    slope = op.kL * op.b * 1e-6 ** (op.b - 1.0)
    np.testing.assert_allclose(
        compiled.vjp(flat, score).cpu().numpy(),
        slope[:, None] * op.H.toarray(),
        rtol=1e-11,
        atol=1e-13,
    )


def test_linear_limit(device):

    op = make_operator(b=1.0, order=2)
    compiled = op.on_device(device)
    fields = np.random.default_rng(394).uniform(0.0, 10.0, (3, 900))
    inputs = torch.as_tensor(fields, device=device)
    expected = (op.H @ fields.T).T * op.kL
    np.testing.assert_allclose(op.predict_db(fields), expected, rtol=1e-13)
    np.testing.assert_allclose(compiled.predict(inputs).cpu().numpy(), expected, rtol=1e-13)
    score = torch.eye(3, dtype=torch.float64, device=device)
    np.testing.assert_allclose(
        compiled.vjp(inputs, score).cpu().numpy(), op.kL[:, None] * op.H.toarray(), atol=1e-13
    )


@pytest.mark.parametrize(
    "options",
    [
        dict(endpoints_km=[]),
        dict(endpoints_km=np.empty((0, 2, 2))),
        dict(endpoints_km=PATHS[0]),
        dict(endpoints_km=np.zeros((1, 2, 2))),
        dict(endpoints_km=np.full((1, 2, 2), np.nan)),
        dict(endpoints_km=np.ma.array(PATHS, mask=True)),
        dict(x_km=X / 2),
        dict(y_km=Y[:29]),
        dict(b=0.0),
        dict(b=np.inf),
        dict(b=True),
        dict(b=[1.0, 1.0]),
        dict(a=-1.0),
        dict(a=np.array([1.0, 2.0, 3.0]) + 1j),
        dict(a=np.nan),
        dict(a=[[1.0], [2.0], [3.0]]),
        dict(length_km=[1.0, 0.0, 1.0]),
        dict(length_km=[2.0]),
        dict(order=1),
        dict(order=True),
        dict(order=2.2),
    ],
)
def test_invalid_operator(options):
    with pytest.raises(ValueError):
        make_operator(**options)


@pytest.mark.parametrize(
    "invalid",
    [
        np.zeros(899),
        np.zeros((30, 31)),
        -np.ones(900),
        np.full(900, np.nan),
        np.ma.array(np.ones(900), mask=True),
    ],
)
def test_invalid_field(invalid):
    with pytest.raises(ValueError):
        make_operator().predict_db(invalid)
