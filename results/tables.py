"""The README's result tables and the power-law fit, computed from results/raw.

The fit uses the seven sizes whose peak is below LIBERO's own resolution. The peak is
parabola-refined; model size leaves out the layers that grow with the number of
bins. The confidence interval bootstraps over sizes.

usage: python results/tables.py
"""

import numpy as np

from common import (FIRST_SIZES, FIT_SIZES, LATER_SIZES, REQUENTIAL_SIZES, TRAINING_STEPS, body_params,
                    load_runs, mean_over_seeds, minus_control, peak, refined_peak)


def model_size_table(sizes):
    print("| model size | peak epiplexity (Mbit) | bins at the peak | same, minus shuffled control |")
    print("|---|---|---|---|")
    for size in sizes:
        real = load_runs(f"model_size_{size}")
        bins, ep = mean_over_seeds(real, "epiplexity_bits")
        control = load_runs(f"model_size_{size}_shuffled")
        print(f"| {size} | {ep.max() / 1e6:.2f} | {peak(bins, ep)} | "
              f"{peak(*minus_control(real, control, 'epiplexity_bits'))} |")
    print()


def training_steps_table():
    print("| model size | " + " | ".join(f"{s} steps" for s in TRAINING_STEPS) + " |")
    print("|---" * (len(TRAINING_STEPS) + 1) + "|")
    for size in ["106K", "607K"]:
        peaks = [peak(*mean_over_seeds(load_runs(f"training_steps_{size}_{s}"), "epiplexity_bits"))
                 for s in TRAINING_STEPS]
        print(f"| {size} | " + " | ".join(map(str, peaks)) + " |")
    print()


def requential_table():
    print("| model size | prequential peak | requential peak | prequential / requential |")
    print("|---|---|---|---|")
    for size in REQUENTIAL_SIZES:
        real, control = load_runs(f"requential_{size}"), load_runs(f"requential_{size}_shuffled")
        peaks = [peak(*minus_control(real, control, key)) for key in ("prequential_bits", "requential_bits")]
        ratio = np.mean([r["prequential_bits"] / r["requential_bits"] for n in real if n <= 512 for r in real[n].values()])
        print(f"| {size} | {peaks[0]} | {peaks[1]} | {ratio:.1f}x |")
    print()


def fit(n_params, peak_bins):
    """Slope of log(peak bins) against log(model size), with R^2 and a 95% bootstrap interval."""
    x, y = np.log(n_params), np.log(peak_bins)
    slope, icpt = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (icpt + slope * x)) ** 2) / np.sum((y - y.mean()) ** 2)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(5000):
        i = rng.integers(0, len(x), len(x))
        if len(set(i)) > 2:
            boot.append(np.polyfit(x[i], y[i], 1)[0])
    return slope, r2, np.percentile(boot, [2.5, 97.5])


def power_law_table():
    n_params, grid, refined = [], [], []
    print("| model size | bins at the peak (grid) | (refined) |\n|---|---|---|")
    for size in FIT_SIZES:
        runs = load_runs(f"model_size_{size}")
        bins, ep = mean_over_seeds(runs, "epiplexity_bits")
        n_params.append(body_params(runs))
        grid.append(peak(bins, ep))
        refined.append(refined_peak(bins, ep))
        print(f"| {size} | {grid[-1]} | {refined[-1]:.0f} |")
    for label, k in [("grid", grid), ("refined", refined)]:
        slope, r2, (lo, hi) = fit(np.array(n_params), np.array(k))
        print(f"{label}: peak bins ~ (model size)^{slope:.2f}  (95% CI [{lo:.2f}, {hi:.2f}], R^2 = {r2:.2f})")
    print()


if __name__ == "__main__":
    print("## Bins at the peak vs. model size\n")
    model_size_table(FIRST_SIZES)
    print("## Three later sizes, new seeds (up to 512 bins)\n")
    model_size_table(LATER_SIZES)
    print("## Bins at the peak vs. training steps\n")
    training_steps_table()
    print("## Prequential vs. requential (both minus the shuffled control)\n")
    requential_table()
    print("## Power-law fit: bins at the peak vs. model size\n")
    power_law_table()
