"""The figures in results/figures.

headline.{pdf,png}
  (a) epiplexity against the number of bins, one curve per model size
      (shading: +-1 s.d. over 3 seeds; stars: each curve's peak)
  (b) the peak against model size, with a power-law fit
  (c) the peak against the number of training steps, for two fixed model sizes

requential.{pdf,png}
  prequential and requential epiplexity from the same runs, both minus the
  shuffled-action control, one panel per model size

usage: python results/make_figures.py
"""

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (FIT_SIZES, REQUENTIAL_SIZES, TRAINING_STEPS, body_params, load_runs, mean_over_seeds,
                             peak, refined_peak)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def bins_axis(ax, axis, ticks):
    """Log axis with plain tick labels (8, 32, ...) instead of powers of two."""
    getattr(ax, f"set_{axis}scale")("log")
    getattr(ax, f"set_{axis}ticks")(ticks)
    getattr(ax, f"set_{axis}ticklabels")([str(t) for t in ticks])
    getattr(ax, f"{axis}axis").set_minor_locator(matplotlib.ticker.NullLocator())


def headline():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(FIT_SIZES)))

    # (a) one curve per model size
    n_params, peak_bins = [], []
    for color, size in zip(colors, FIT_SIZES):
        runs = load_runs(f"model_size_{size}")
        bins, ep = mean_over_seeds(runs, "epiplexity_bits")
        sd = np.array([np.std([r["epiplexity_bits"] for r in runs[n].values()]) for n in bins])
        ep, sd = ep / 1e6, sd / 1e6
        n_params.append(body_params(runs))
        peak_bins.append(refined_peak(bins, ep))
        a.plot(bins, ep, "-", lw=1.2, color=color, label=size)
        a.fill_between(bins, ep - sd, ep + sd, color=color, alpha=0.2, lw=0)
        j = int(np.argmax(ep))
        a.plot(bins[j], ep[j], "*", ms=8, color=color, mec="k", mew=0.4, zorder=3)
    bins_axis(a, "x", [8, 32, 128, 512, 4096])
    a.set(xlabel="number of bins $K$", ylabel="epiplexity (Mbit)",
          title="(a) Epiplexity peaks in the middle")
    a.set_ylim(0, 4.9)
    a.legend(title="model size", fontsize=6.5, title_fontsize=6.5, loc="upper left", ncol=4,
             handlelength=1.0, columnspacing=0.8, labelspacing=0.2)

    # (b) peak vs. model size
    n_params, peak_bins = np.array(n_params), np.array(peak_bins)
    slope, icpt = np.polyfit(np.log(n_params), np.log(peak_bins), 1)
    x = np.logspace(np.log10(n_params.min() * 0.8), np.log10(n_params.max() * 1.25), 50)
    b.plot(x, np.exp(icpt) * x ** slope, "--", color="0.5", lw=0.9, label=f"trend: $K^* \\propto N^{{{slope:.2f}}}$")
    b.scatter(n_params, peak_bins, c=colors, s=22, zorder=3, edgecolor="k", lw=0.4)
    b.set_xscale("log")
    bins_axis(b, "y", [32, 64, 128, 256, 512])
    b.set(xlabel="model size $N$ (parameters)", ylabel="bins at the peak $K^*$", title="(b) Bigger models: more bins")
    b.legend(loc="upper left", fontsize=7)

    # (c) peak vs. training updates
    for size, marker, color in [("106K", "o", colors[2]), ("607K", "s", colors[4])]:
        peaks = [peak(*mean_over_seeds(load_runs(f"training_steps_{size}_{s}"), "epiplexity_bits"))
                 for s in TRAINING_STEPS]
        c.plot(TRAINING_STEPS, peaks, "-" + marker, ms=4.5, lw=1.2, color=color, mec="k", mew=0.4,
               label=f"{size} params")
    c.set_xscale("log")
    c.set_xticks(TRAINING_STEPS)
    c.set_xticklabels(["455", "1.8k", "7.3k"])
    c.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    bins_axis(c, "y", [16, 32, 64, 128, 256, 512])
    c.set(xlabel="training steps", ylabel="bins at the peak $K^*$", title="(c) Longer training: more bins")
    c.legend(loc="upper left", fontsize=7)

    plt.tight_layout(pad=0.3, w_pad=1.0)
    plt.savefig(f"{OUT}/headline.pdf")
    plt.savefig(f"{OUT}/headline.png", dpi=200)
    print(f"saved {OUT}/headline.pdf (fit slope {slope:.3f})")


def per_seed_minus_control(real, control, key):
    """Bin counts, mean and s.d. over seeds of (real - shuffled control)."""
    bins = np.array(sorted(real))
    diffs = [[real[n][s][key] - control[n][s][key] for s in real[n] if s in control[n]] for n in bins]
    return bins, np.array([np.mean(d) for d in diffs]), np.array([np.std(d) for d in diffs])


def requential():
    fig, axes = plt.subplots(1, len(REQUENTIAL_SIZES), figsize=(7.2, 2.1), sharey=True)
    styles = {"prequential_bits": ("prequential", "-", "0.35"), "requential_bits": ("requential", "-", "C3")}
    for ax, size in zip(axes, REQUENTIAL_SIZES):
        real, control = load_runs(f"requential_{size}"), load_runs(f"requential_{size}_shuffled")
        for key, (label, ls, color) in styles.items():
            bins, m, sd = per_seed_minus_control(real, control, key)
            m, sd = m / 1e6, sd / 1e6
            ax.plot(bins, m, ls, lw=1.2, color=color, label=label)
            ax.fill_between(bins, m - sd, m + sd, color=color, alpha=0.2, lw=0)
            j = int(np.argmax(m))
            ax.plot(bins[j], m[j], "*", ms=8, color=color, mec="k", mew=0.4, zorder=3)
        bins_axis(ax, "x", [8, 32, 128, 512, 2048])
        ax.set(xlabel="number of bins $K$", title=f"{size} params")
    axes[0].set_ylabel("epiplexity (Mbit)")
    axes[-1].legend(loc="upper left", fontsize=7)
    plt.tight_layout(pad=0.3, w_pad=1.0)
    plt.savefig(f"{OUT}/requential.pdf")
    plt.savefig(f"{OUT}/requential.png", dpi=200)
    print(f"saved {OUT}/requential.pdf")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    os.makedirs(OUT, exist_ok=True)
    headline()
    requential()
