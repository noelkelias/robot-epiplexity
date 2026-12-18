"""Loading runs from results/raw and finding where epiplexity peaks.

Results folders are named by what they vary:
  model_size_<N>[_shuffled]       one pass, batch 32, one model size
  training_steps_<N>_<steps>      one pass at a fixed size, with 455 / 1822 / 7288 steps
  synthetic_noise_<sigma>         synthetic data with known noise
  requential_<N>[_shuffled]       requential and prequential from the same run
"""

import glob
import json
import os
from collections import defaultdict

import numpy as np

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")

# model size label -> (width, depth), smallest first
MODEL_SIZES = {"29K": (32, 2), "61K": (48, 2), "106K": (64, 2), "345K": (96, 3),
               "607K": (128, 3), "944K": (160, 3), "1.8M": (192, 4), "3.2M": (256, 4)}
# sizes run with up to 4096 bins (seeds 0-2); the others were added later (seeds 3-5, up to 512 bins)
FIRST_SIZES = ["29K", "106K", "607K", "1.8M", "3.2M"]
LATER_SIZES = ["61K", "345K", "944K"]
# sizes whose peak is below LIBERO's own resolution (the 3.2M model peaks right at it)
FIT_SIZES = ["29K", "61K", "106K", "345K", "607K", "944K", "1.8M"]
TRAINING_STEPS = [455, 1822, 7288]
REQUENTIAL_SIZES = ["29K", "106K", "607K"]


def load_runs(name):
    """{n_bins: {seed: run}} for one results folder."""
    runs = defaultdict(dict)
    for path in glob.glob(os.path.join(RAW, name, "bins*_seed*.json")):
        with open(path) as f:
            r = json.load(f)
        runs[r["n_bins"]][r["seed"]] = r
    return runs


def mean_over_seeds(runs, key, max_bins=None):
    """Bin counts and the seed-mean of `key` at each (nan where a run did not record it)."""
    bins = np.array(sorted(n for n in runs if max_bins is None or n <= max_bins))
    v = np.array([np.mean([r.get(key, np.nan) for r in runs[n].values()]) for n in bins])
    return bins, v


def minus_control(real, control, key):
    """Epiplexity on real actions minus on shuffled actions, paired by bins and seed."""
    bins = np.array(sorted(set(real) & set(control)))
    v = np.array([np.mean([real[n][s][key] - control[n][s][key] for s in set(real[n]) & set(control[n])])
                  for n in bins])
    return bins, v


def peak(bins, v):
    return int(bins[int(np.argmax(v))])


def refined_peak(bins, v):
    """Peak from a parabola in log2(bins) through the highest point and its two neighbours."""
    i = int(np.argmax(v))
    if i in (0, len(bins) - 1):
        return float(bins[i])
    a, b, _ = np.polyfit(np.log2(bins[i - 1:i + 2]), v[i - 1:i + 2], 2)
    return float(2 ** (-b / (2 * a)))


def body_params(runs):
    """Model size without the layers that grow with the number of bins."""
    n_bins = min(runs)
    r = next(iter(runs[n_bins].values()))
    return r["n_params"] - (14 * n_bins * r["width"] + 7 * n_bins)
