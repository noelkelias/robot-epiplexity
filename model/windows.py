"""Fixed-length windows of (state, action) steps, cut from whole demonstrations.

A window never crosses an episode boundary. Two ways of drawing them:
  - random windows (any start), used for evaluation;
  - disjoint windows (a new one every `history` steps), used for one-pass training,
    where each step must be seen exactly once.
"""

import numpy as np
import torch

from model.tokenize import to_bins


class Windows:
    def __init__(self, obs, act, ep_start, episodes, history, n_bins, mean, std, device,
                 action_noise=0.0, noise_seed=0):
        lengths = np.diff(np.append(ep_start, len(obs)))
        long_enough = [e for e in episodes if lengths[e] >= history]
        self.starts = np.concatenate(
            [np.arange(ep_start[e], ep_start[e] + lengths[e] - history + 1) for e in long_enough])
        self.disjoint = np.concatenate(
            [np.arange(ep_start[e], ep_start[e] + lengths[e] - history + 1, history) for e in long_enough])

        # Noise is added before binning only; the error target stays the clean action.
        noise = np.random.default_rng(noise_seed).standard_normal(act.shape).astype(np.float32)
        tokens = to_bins(act + action_noise * noise, n_bins)

        self.obs = torch.tensor((obs - mean) / std, dtype=torch.float32, device=device)
        self.tok = torch.tensor(tokens, device=device)
        self.act = torch.tensor(np.clip(act, -1, 1), dtype=torch.float32, device=device)
        self.history = history
        self.device = device

    def batch(self, batch_size, rng, starts=None):
        """batch_size windows: random ones from rng, or the given start indices."""
        if starts is None:
            starts = self.starts[rng.integers(0, len(self.starts), batch_size)]
        idx = torch.from_numpy(starts).to(self.device)
        steps = idx[:, None] + torch.arange(self.history, device=self.device)[None]
        return self.obs[steps], self.tok[steps], self.act[steps]
