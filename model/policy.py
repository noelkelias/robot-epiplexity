"""The model: a small causal transformer over tokenized actions.

Each step becomes 8 tokens, [state, a_1, ..., a_7]. The state token predicts a_1,
a_1 predicts a_2, and so on, so every action dimension is predicted from the
history and the dimensions before it. Width and depth set the model's size.

The embedding and output layers have 7 * n_bins rows, so they grow with the number
of bins; the model sizes we report leave them out.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

A_DIM = 7


class Policy(nn.Module):
    def __init__(self, obs_dim, n_bins, history, width=256, depth=4, heads=4):
        super().__init__()
        self.n_bins = n_bins
        self.obs_in = nn.Linear(obs_dim, width)
        self.tok_emb = nn.Embedding(A_DIM * n_bins, width)
        self.pos = nn.Parameter(torch.zeros(1, history * (A_DIM + 1), width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, 0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, depth)
        self.ln = nn.LayerNorm(width)
        self.head = nn.Linear(width, A_DIM * n_bins)
        T = history * (A_DIM + 1)
        self.register_buffer("mask", torch.triu(torch.full((T, T), float("-inf")), 1))
        self.register_buffer("dim_offset", torch.arange(A_DIM) * n_bins)

    def forward(self, obs, tok):
        """Logits (batch, history, 7, n_bins) for every action token of every step."""
        B, H, _ = obs.shape
        state = self.obs_in(obs)[:, :, None]
        actions = self.tok_emb(tok + self.dim_offset)
        x = torch.cat([state, actions], 2).reshape(B, H * (A_DIM + 1), -1) + self.pos
        h = self.ln(self.tf(x, mask=self.mask, is_causal=True))
        h = h.reshape(B, H, A_DIM + 1, -1)[:, :, :A_DIM]  # position j predicts a_{j+1}
        logits = self.head(h).reshape(B, H, A_DIM, A_DIM, self.n_bins)
        j = torch.arange(A_DIM, device=obs.device)
        return logits[:, :, j, j]  # each position uses the head of the dimension it predicts


def nll_bits(logits, tok):
    """Code length of each action token, in bits."""
    return F.cross_entropy(logits.flatten(0, 2).float(), tok.flatten(), reduction="none") / math.log(2)
