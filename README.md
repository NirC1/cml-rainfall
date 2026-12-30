# Rainfall reconstruction from microwave links

A commercial microwave link (CML) reports signal loss along the path between
two antennas. A shower near either end can produce the same loss. Four
successive measurements can help locate the shower as it moves.

This Python package fits **rain rate, displacement and intensity change**
from four five-minute frames of rain attenuation. It reconstructs the current
rain field on a 30 × 30 grid with 1 km spacing and forecasts six more frames,
including total rainfall over the next half hour.

![A simulated shower and its reconstruction move southeast. The top left panel shows the microwave links. The other columns compare five-minute and thirty-minute forecasts with the simulated fields.](docs/forecast.png)

The [example](examples/forecast.py) above simulates a translating shower and
180 links. Both rows use the same rain-rate scale. Only the four frames ending
at the issue time enter the fit.

## Run the example

Use Python 3.10 or later. The following commands create an isolated CPU
installation on Linux. The example generates its own data.

```bash
git clone https://github.com/NirC1/cml-rainfall.git
cd cml-rainfall
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6"
python -m pip install ".[plot]"
python examples/forecast.py --plot forecast.png
```

If a compatible PyTorch build is already installed, keep it and skip the
PyTorch installation command. For a numerical run without plotting, install
with `python -m pip install .` and run `python examples/forecast.py`.

The simulated shower moves 0.75 km east and 0.50 km south every five minutes.
The example adds Gaussian noise with a standard deviation of 0.05 dB using
seed 72. Persistence holds the estimated current map fixed. These are root
mean square errors across the 900 grid points for this single synthetic case.

| Quantity | Moving estimate | Persistence |
| --- | ---: | ---: |
| Current rate (mm/h) | 0.071 | 0.071 |
| Rate at +5 min (mm/h) | 0.065 | 0.313 |
| Rate at +30 min (mm/h) | 0.139 | 1.508 |
| Total over the next 30 min (mm) | 0.042 | 0.463 |

The simulator uses the same path integral as the estimator. This makes the
example useful for checking the implementation. Performance on real storms
depends on link coverage, signal processing and how the rain evolves.

## Use your own measurements

Supply **rain attenuation in dB** after removing baseline and other losses.
Raw received power in dBm requires preprocessing. Keep the same link order in
all arrays, omit paths with missing data from the entire window, and retain
measured zeros.

| Input | Shape | Meaning |
| --- | --- | --- |
| `endpoints_km` | `(links, 2, 2)` | Two projected (x, y) positions per link in km |
| `x_km`, `y_km` | `(30,)` each | Increasing grid coordinates with 1 km spacing |
| `a`, `b` | Scalar or `(links,)` | Specific attenuation coefficients for rates in mm/h and loss in dB/km |
| `sd_db` | Scalar or `(links,)` | Positive measurement error standard deviation in dB |
| `history_db` | `(4, links)` | Completed five-minute measurements, oldest first |

```python
from cml_rainfall import AttenuationOperator, NonlinearRainEstimator

radio = AttenuationOperator(endpoints_km, x_km=x_km, y_km=y_km, a=a, b=b)
estimator = NonlinearRainEstimator(radio, observation_sd_db=sd_db)
fit = estimator.fit(history_db)

current = fit.current_mm_h[0]  # Last completed interval
future = fit.forecast_mm_h[0, 1:]  # Six future rate maps
depth = fit.forecast_depth_mm[0]  # Next 30 minutes, in mm
predicted_db = radio.predict_db(current)
```

Every output retains a leading window axis. Pass `(windows, 4, links)` for
a batch of independent fits. Maps use row y and column x. Select
`device="cuda"` on the estimator to use a compatible NVIDIA GPU.

## How it works

1. Fit a moving rain pattern, its displacement and a change in intensity to
   all four measurement frames. Use three initial guesses for motion.
2. Hold the fitted motion and intensity change fixed. Refine four smooth
   nonnegative maps, penalizing errors in the readings and departures from
   the predicted motion.
3. Move and rescale the last map in five-minute steps. Sum the six future
   rates multiplied by 5/60 hours to get rainfall depth.

Both fitting stages integrate the nonlinear attenuation law **along each
link**. The package also exposes the linear path-average matrix for analysis
and comparisons. See the [method and equations](docs/method.md) for the two
objectives, numerical approximations, controls and limitations. The estimator
returns one solution. The readings can be consistent with many different
rain maps.

## Test and develop

In the same environment, install the development dependencies and run

```bash
python -m pip install -e ".[dev,plot]"
python -m pytest -q
ruff check .
ruff format --check .
python -m build
```

The tests check the path integral against independent numerical integration,
compare gradients with finite differences, verify the linear limit and
recompute the forecast with a separate interpolation routine. GPU tests run
when CUDA is available. [Continuous integration](.github/workflows/tests.yml)
tests the built wheel on CPU.
