"""Uniform binning of continuous actions.

Every action dimension lives in [-1, 1] and is cut into n_bins equal bins, so each
bin is 2 / n_bins wide. This is the simplest tokenizer used by robot policies, and
n_bins is what we sweep.
"""

import numpy as np


def to_bins(actions, n_bins):
    """Continuous actions in [-1, 1] to integer bins 0 .. n_bins - 1."""
    a = np.clip(actions, -1, 1)
    return np.clip(((a + 1) / 2 * n_bins).astype(np.int64), 0, n_bins - 1)


def bin_centers(n_bins):
    """The continuous value each bin decodes to."""
    return -1 + (np.arange(n_bins) + 0.5) * (2 / n_bins)
