"""Synthetic trajectories where we know exactly what is learnable.

Each episode has 7 action dimensions, a_j(t) = 0.8 sin(2 pi f_j t / T + phi_j) + sigma * noise,
with f_j and phi_j drawn per episode. The state is [sin, cos of each phase, t / T],
so the clean action is a fixed function of the state and only the noise is
unpredictable. We expected bins much finer than sigma to add no learnable structure.

Output has the same format as prepare_libero.py.
"""

import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", type=float, required=True, help="action noise std")
    ap.add_argument("--episodes", type=int, default=4500)
    ap.add_argument("--T", type=int, default=150, help="steps per episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    E, T = args.episodes, args.T
    t = np.arange(T)[None, :, None] / T
    freq = rng.uniform(0.5, 3.0, (E, 1, 7))
    phase0 = rng.uniform(0, 2 * np.pi, (E, 1, 7))
    phase = 2 * np.pi * freq * t + phase0
    actions = np.clip(0.8 * np.sin(phase) + args.sigma * rng.standard_normal((E, T, 7)), -1, 1)
    obs = np.concatenate([np.sin(phase), np.cos(phase), np.broadcast_to(t, (E, T, 1))], -1)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out,
             obs=obs.reshape(-1, 15).astype(np.float32),
             actions=actions.reshape(-1, 7).astype(np.float32),
             ep_start=np.arange(E) * T,
             task_id=np.arange(E) % 90)  # 90 pseudo-tasks, so the 5-per-task validation split works
    print(args.out, obs.shape)


if __name__ == "__main__":
    main()
