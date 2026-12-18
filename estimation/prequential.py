"""Prequential epiplexity from a loss curve (Finzi et al., 2026).

epiplexity = sum over training of (online loss - final loss), in bits, where the
online loss of each batch is measured before the model trains on it and each step of
data is seen once.

`cap` is the entropy of each dimension's bin histogram. Capping the curve at it means
that learning how often each bin occurs, which grows with the number of bins by
itself, does not count as structure.
"""

import numpy as np
import torch


def bin_entropy_bits(tok, n_bins):
    """Mean over action dimensions of the entropy of the bin histogram."""
    h = []
    for j in range(tok.shape[1]):
        p = torch.bincount(tok[:, j], minlength=n_bins).float()
        p = p[p > 0] / p.sum()
        h.append(-(p * p.log2()).sum().item())
    return float(np.mean(h))


def one_pass_epiplexity(online_bits, final_bits, cap, tokens_per_step):
    """Raw and capped epiplexity from per-batch online losses."""
    online = np.asarray(online_bits)
    raw = np.sum(online - final_bits) * tokens_per_step
    capped = np.sum(np.maximum(np.minimum(online, cap) - final_bits, 0)) * tokens_per_step
    return float(raw), float(capped)

