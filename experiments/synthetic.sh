#!/usr/bin/env bash
# Synthetic trajectories with a known noise level sigma, 1.8M model.
set -euo pipefail
for sigma in 0.004 0.016 0.064; do
  python -m data.make_synthetic --sigma $sigma --seed 0 --out data/syn_$sigma/train.npz
  python -m data.make_synthetic --sigma $sigma --seed 1 --episodes 500 --out data/syn_$sigma/heldout.npz
  BINS="8 16 32 64 128 256 512 1024 2048 4096" OUT=results/raw/synthetic_noise_$sigma \
    ARGS="--batch 32 --width 192 --depth 4 --train data/syn_$sigma/train.npz --heldout data/syn_$sigma/heldout.npz" \
    bash experiments/sweep.sh
done
