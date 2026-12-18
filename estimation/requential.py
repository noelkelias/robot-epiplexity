"""Requential epiplexity (Finzi et al., 2026, Sec. 4), next to the prequential estimate.

Two models of the same size go through the data together, one pass:
  - the teacher trains on the real actions, exactly like a one-pass prequential run,
    so its online losses give the prequential epiplexity as well;
  - the student never sees the real actions. At each step the teacher samples
    action tokens for the batch's real states, and the student trains on those.

The cost of sending the student's training run is, per step, the KL from teacher
to student on the sampled tokens, so

    epiplexity (requential) = sum over steps of KL(teacher_i || student_i)   (in bits)

This is an explicit code, so unlike the prequential estimate it is a real upper
bound. It costs more because the teacher has to sample 7 * history tokens per window.

usage: python -m estimation.requential --bins 64 --width 64 --depth 2 --out results/raw/requential_106K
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
from estimation.train import DEVICE, evaluate, load, split_episodes
from model.policy import A_DIM, Policy, nll_bits
from model.windows import Windows


@torch.no_grad()
def sample_actions(teacher, obs, history):
    """Sample every action token of every window from the teacher, one token at a time."""
    tok = torch.zeros(obs.shape[0], history, A_DIM, dtype=torch.long, device=obs.device)
    for h in range(history):
        for j in range(A_DIM):
            with torch.autocast(DEVICE, torch.bfloat16):
                logits = teacher(obs, tok)[:, h, j]
            tok[:, h, j] = torch.multinomial(logits.float().softmax(-1), 1)[:, 0]
    return tok


def kl_bits(teacher_logits, student_logits):
    """KL(teacher || student) of each token's distribution over bins, in bits."""
    log_p = teacher_logits.float().log_softmax(-1)
    log_q = student_logits.float().log_softmax(-1)
    return (log_p.exp() * (log_p - log_q)).sum(-1) / math.log(2)


def make_model(obs_dim, args):
    model = Policy(obs_dim, args.bins, args.history, width=args.width, depth=args.depth,
                   heads=max(1, args.width // 64)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100))
    return model, opt, sched


def train_step(model, opt, sched, obs, tok):
    with torch.autocast(DEVICE, torch.bfloat16):
        loss = nll_bits(model(obs, tok), tok).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    return loss.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", type=int, required=True, help="bins per action dimension")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", default="data/libero_90.npz")
    ap.add_argument("--history", type=int, default=10, help="steps of history the model sees")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--shuffle_actions", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    n_bins, batch_size = args.bins, args.batch

    obs, act, ep_start, task_id = load(args.train)
    if args.shuffle_actions:
        act = act[np.random.default_rng(7).permutation(len(act))]
    train_eps, val_eps = split_episodes(task_id, len(ep_start))
    mean, std = obs.mean(0), obs.std(0) + 1e-6
    window = dict(history=args.history, n_bins=n_bins, mean=mean, std=std, device=DEVICE)
    train = Windows(obs, act, ep_start, train_eps, noise_seed=1, **window)
    val = Windows(obs, act, ep_start, val_eps, noise_seed=2, **window)

    teacher, t_opt, t_sched = make_model(obs.shape[1], args)
    student, s_opt, s_sched = make_model(obs.shape[1], args)
    order = np.random.default_rng(args.seed + 1).permutation(train.disjoint)
    steps = len(order) // batch_size
    tokens_per_step = batch_size * args.history * A_DIM

    online, kl = [], []  # teacher's loss before each update; KL per token at each step
    t0 = time.time()
    for step in range(steps):
        o, t, _ = train.batch(batch_size, None, order[step * batch_size:(step + 1) * batch_size])
        online.append(train_step(teacher, t_opt, t_sched, o, t))

        sampled = sample_actions(teacher, o, args.history)
        with torch.no_grad(), torch.autocast(DEVICE, torch.bfloat16):
            kl.append(kl_bits(teacher(o, sampled), student(o, sampled)).mean().item())
        train_step(student, s_opt, s_sched, o, sampled)

    cap = bin_entropy_bits(train.tok, n_bins)
    teacher_final = evaluate(teacher, val, n_bins, 64, batch_size, 1234)[0]
    student_final = evaluate(student, val, n_bins, 64, batch_size, 1234)[0]
    preq_raw, preq_capped = one_pass_epiplexity(online, teacher_final, cap, tokens_per_step)
    result = dict(
        n_bins=n_bins, seed=args.seed, history=args.history, width=args.width, depth=args.depth,
        shuffle_actions=args.shuffle_actions,
        steps=steps, tokens_per_step=tokens_per_step, n_params=sum(p.numel() for p in teacher.parameters()),
        requential_bits=float(np.sum(kl) * tokens_per_step),
        prequential_bits=preq_capped, prequential_raw_bits=preq_raw,
        teacher_val_bits=teacher_final, student_val_bits=student_final, bin_entropy_bits=cap,
        kl=kl[::max(1, len(kl) // 500)], online=online[::max(1, len(online) // 500)],
        minutes=(time.time() - t0) / 60,
    )
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"bins{n_bins}_seed{args.seed}.json"), "w") as f:
        json.dump(result, f)
    print(json.dumps({k: v for k, v in result.items() if k not in ("kl", "online")}))


if __name__ == "__main__":
    main()
