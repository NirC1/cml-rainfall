"""Reconstruct a simulated shower from four attenuation frames and forecast 30 minutes.

Run `python examples/forecast.py` or add `--plot docs/forecast.png` to draw the maps.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from cml_rainfall import AttenuationOperator, NonlinearRainEstimator

AXIS_KM = np.arange(30) + 0.5
NOISE_SD_DB = 0.05
STEPS = (0, 1, 6)


def network():
    """Build 180 five-kilometre links with illustrative power-law coefficients."""
    paths = []
    for y in range(1, 30, 2):
        for x in range(0, 30, 5):
            paths.append([(x, y), (x + 5, y)])
            paths.append([(y, x), (y, x + 5)])
    return AttenuationOperator(
        paths, x_km=AXIS_KM, y_km=AXIS_KM, a=0.12, b=np.tile([0.9, 1.1], len(paths) // 2)
    )


def rain(step):
    """Move the storm 0.75 km east and 0.5 km south every five minutes."""
    x, y = np.meshgrid(AXIS_KM, AXIS_KM)
    radius_sq = (x - 15 - 0.75 * step) ** 2 + (y - 14 + 0.5 * step) ** 2
    return 8 * np.exp(-radius_sq / 18)


def rmse(estimate, truth):
    return np.sqrt(np.mean((estimate - truth) ** 2))


def report(forecast, depth, truth):
    # Persistence holds the reconstructed current map fixed for all six steps.
    current = forecast[0]
    print(f"{'Field RMSE':<23}{'Model':>10}{'Persistence':>15}")
    for step in STEPS:
        label = "Current" if step == 0 else f"+{5 * step} min"
        error = rmse(forecast[step], truth[step])
        baseline = rmse(current, truth[step])
        print(f"{label + ' (mm/h)':<23}{error:10.3f}{baseline:15.3f}")

    # Each future rate contributes five minutes of rain. Exclude the current bin.
    true_depth = truth[1:].sum(axis=0) * (5 / 60)
    print(
        f"{'30 min total (mm)':<23}{rmse(depth, true_depth):10.3f}"
        f"{rmse(current * 0.5, true_depth):15.3f}"
    )


def plot_maps(path, links, forecast, truth):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap

    colors = ["#f3f7fa", "#9ddddd", "#29afa9", "#106f95", "#263068"]
    cmap = LinearSegmentedColormap.from_list("rain", colors)
    ink = "#19354a"
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.8), layout="constrained")
    for column, step in enumerate(STEPS):
        top, bottom = axes[:, column]
        title = "Current" if step == 0 else f"+{step * 5} min"
        top.set_title(title, color=ink, weight="bold", pad=9)
        for ax, field in ((top, truth[step]), (bottom, forecast[step])):
            image = ax.imshow(
                field,
                origin="lower",
                extent=(0, 30, 0, 30),
                interpolation="nearest",
                cmap=cmap,
                vmin=0,
                vmax=8,
            )
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_color("#c6d5df")
        error = rmse(forecast[step], truth[step])
        bottom.set_xlabel(f"RMSE {error:.3f} mm/h", color=ink, labelpad=8)

    # The same paths measure all four input frames. Show their locations once.
    network_ax = axes[0, 0]
    network_ax.add_collection(LineCollection(links, colors=ink, alpha=0.28, linewidths=0.55))
    network_ax.scatter(*np.unique(links.reshape(-1, 2), axis=0).T, s=3, lw=0, color=ink, alpha=0.6)
    network_ax.text(
        1,
        1.1,
        f"{len(links)} links  ·  5 km each",
        color=ink,
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94},
    )
    axes[0, 0].set_ylabel("Simulation", color=ink, weight="bold", labelpad=10)
    axes[1, 0].set_ylabel("Estimate", color=ink, weight="bold", labelpad=10)
    scale = fig.colorbar(image, ax=axes, ticks=range(0, 9, 2), shrink=0.78, aspect=25)
    scale.set_label("Rain rate (mm/h)", color=ink, labelpad=9)
    scale.ax.tick_params(colors=ink)
    scale.outline.set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plot", type=Path, metavar="PATH", help="save a figure (requires the plot extra)"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)  # Small sparse operations run efficiently on one CPU thread.

    radio = network()
    history = np.stack([rain(step) for step in (-3, -2, -1, 0)])
    db = radio.predict_db(history)
    rng = np.random.default_rng(72)
    db += rng.normal(0, NOISE_SD_DB, db.shape)

    estimator = NonlinearRainEstimator(radio, observation_sd_db=NOISE_SD_DB, device="cpu")
    fit = estimator.fit(db)
    forecast = fit.forecast_mm_h[0]  # One window, from the current rate through +30 min.
    dx, dy, log_gain = fit.motion_per_5min[0]
    print(f"Per 5 min   dx {dx:+.3f} km, dy {dy:+.3f} km, log gain {log_gain:+.5f}")

    truth = np.stack([rain(step) for step in range(7)])
    report(forecast, fit.forecast_depth_mm[0], truth)
    if args.plot:
        plot_maps(args.plot, radio.endpoints_km, forecast, truth)


if __name__ == "__main__":
    main()
