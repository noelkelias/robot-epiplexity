"""Train one model on tokenized LIBERO actions and measure its epiplexity.

One run = one (number of bins, model size, seed). It writes
results/raw/<experiment>/bins{n}_seed{s}.json with the epiplexity (raw and capped),
the final and held-out code lengths, and the held-out action error.

Data:
  - train:    LIBERO-90, minus 5 demos per task kept aside to measure the final loss
  - held-out: LIBERO-10, whose tasks never appear in training

Training is a single pass: each disjoint window is seen once (batch 32 -> 1,822
training steps), and each batch is scored before the model trains on it.

--shuffle_actions permutes action rows across the dataset. That keeps every bin's
frequency and the model's size, but removes any link between action, state and
history, so whatever epiplexity is left comes from the bins themselves.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from estimation.prequential import bin_entropy_bits, one_pass_epiplexity
from model.policy import A_DIM, Policy, nll_bits
from model.windows import Windows

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load(path):
    d = np.load(path)
    return d["obs"], d["actions"], d["ep_start"], d["task_id"]


@torch.no_grad()
def evaluate(model, data, n_bins, n_batches, batch_size, seed):
    """Mean bits per token, action error (most likely bin and expected value), bits per dim.

    The seed is fixed so every evaluation in a run uses the same windows.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    centers = -1 + (torch.arange(n_bins, device=data.device).float() + 0.5) * (2 / n_bins)
    bits, mse_argmax, mse_mean = 0.0, 0.0, 0.0
    per_dim = torch.zeros(A_DIM, device=data.device)
    for _ in range(n_batches):
        obs, tok, act = data.batch(batch_size, rng)
        with torch.autocast(DEVICE, torch.bfloat16):
            logits = model(obs, tok)
        nb = nll_bits(logits, tok).reshape(batch_size, -1, A_DIM)
        bits += nb.mean().item()
        per_dim += nb.mean((0, 1))
        mse_argmax += F.mse_loss(centers[logits.argmax(-1)], act).item()
        mse_mean += F.mse_loss((logits.float().softmax(-1) * centers).sum(-1), act).item()
    model.train()
    return bits / n_batches, mse_argmax / n_batches, (per_dim / n_batches).tolist(), mse_mean / n_batches


def split_episodes(task_id, n_episodes):
    """5 demos per training task for the final loss; the same split for every run."""
    rng = np.random.default_rng(0)
    val = np.concatenate([rng.permutation(np.where(task_id == t)[0])[:5] for t in np.unique(task_id)])
    return np.setdiff1d(np.arange(n_episodes), val), val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", type=int, required=True, help="bins per action dimension")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", default="data/libero_90.npz")
    ap.add_argument("--heldout", default="data/libero_10.npz")
    ap.add_argument("--history", type=int, default=10, help="steps of history the model sees")
    ap.add_argument("--batch", type=int, default=32, help="batch size; sets the number of training steps")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval_batches", type=int, default=16)
    ap.add_argument("--action_noise", type=float, default=0.0, help="noise std added before binning")
    ap.add_argument("--shuffle_actions", action="store_true")
    ap.add_argument("--out", required=True, help="e.g. results/raw/model_size_106K")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    n_bins, batch_size = args.bins, args.batch

    obs, act, ep_start, task_id = load(args.train)
    if args.shuffle_actions:
        act = act[np.random.default_rng(7).permutation(len(act))]
    train_eps, val_eps = split_episodes(task_id, len(ep_start))
    mean, std = obs.mean(0), obs.std(0) + 1e-6
    window = dict(history=args.history, n_bins=n_bins, mean=mean, std=std, device=DEVICE,
                  action_noise=args.action_noise)
    train = Windows(obs, act, ep_start, train_eps, noise_seed=1, **window)
    val = Windows(obs, act, ep_start, val_eps, noise_seed=2, **window)

    ho_obs, ho_act, ho_start, _ = load(args.heldout)
    if args.shuffle_actions:
        ho_act = ho_act[np.random.default_rng(8).permutation(len(ho_act))]
    heldout = Windows(ho_obs, ho_act, ho_start, np.arange(len(ho_start)), noise_seed=3, **window)

    model = Policy(obs.shape[1], n_bins, args.history, width=args.width, depth=args.depth,
                   heads=max(1, args.width // 64)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(args.seed + 1)

    order = np.random.default_rng(args.seed + 1).permutation(train.disjoint)
    steps = len(order) // batch_size
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100))

    tokens_per_step = batch_size * args.history * A_DIM
    online = []  # loss of each batch before training on it
    t0 = time.time()
    curve = [(0, evaluate(model, val, n_bins, args.eval_batches, batch_size, 1234)[0], float("nan"))]
    for step in range(steps):
        o, t, _ = train.batch(batch_size, rng, order[step * batch_size:(step + 1) * batch_size])
        with torch.autocast(DEVICE, torch.bfloat16):
            loss = nll_bits(model(o, t), t).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        online.append(loss.item())

    cap = bin_entropy_bits(train.tok, n_bins)
    final = evaluate(model, val, n_bins, 64, batch_size, 1234)[0]
    curve.append((steps, final, float(np.mean(online))))
    raw, capped = one_pass_epiplexity(online, final, cap, tokens_per_step)

    ho_bits, ho_mse, ho_dims, ho_mse_mean = evaluate(model, heldout, n_bins, 64, batch_size, 99)
    _, va_mse, _, va_mse_mean = evaluate(model, val, n_bins, 64, batch_size, 98)
    log2_width = math.log2(2 / n_bins)  # turns bits per bin into bits of a continuous density
    result = dict(
        n_bins=n_bins, seed=args.seed, history=args.history, width=args.width, depth=args.depth,
        action_noise=args.action_noise, shuffle_actions=args.shuffle_actions,
        bin_width=2 / n_bins, steps=steps, tokens_per_step=tokens_per_step,
        n_params=sum(p.numel() for p in model.parameters()),
        epiplexity_bits=capped, epiplexity_raw_bits=raw, bin_entropy_bits=cap,
        val_final_bits=float(final), val_final_cont_bits=float(final + log2_width),
        val_mse=va_mse, val_mse_mean=va_mse_mean,
        heldout_bits=ho_bits, heldout_cont_bits=ho_bits + log2_width,
        heldout_mse=ho_mse, heldout_mse_mean=ho_mse_mean, heldout_bits_per_dim=ho_dims,
        online=online[::max(1, len(online) // 500)], curve=curve, minutes=(time.time() - t0) / 60,
    )
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"bins{n_bins}_seed{args.seed}.json"), "w") as f:
        json.dump(result, f)
    print(json.dumps({k: v for k, v in result.items() if k not in ("online", "curve", "heldout_bits_per_dim")}))


if __name__ == "__main__":
    main()
