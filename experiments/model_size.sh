#!/usr/bin/env bash
# One-pass epiplexity for eight model sizes, each with a shuffled-action control.
# The first five go up to 4096 bins (seeds 0-2); three sizes added later go up to 512 (seeds 3-5).
set -euo pipefail
run_size() {  # label width depth bins seeds
  for shuffle in "" "_shuffled"; do
    BINS="$4" SEEDS="$5" OUT=results/raw/model_size_$1$shuffle \
      ARGS="--batch 32 --width $2 --depth $3 ${shuffle:+--shuffle_actions}" bash experiments/sweep.sh
  done
}
ALL="8 16 32 64 128 256 512 1024 2048 4096"
run_size 29K  32  2 "$ALL" "0 1 2"
run_size 106K 64  2 "$ALL" "0 1 2"
run_size 607K 128 3 "$ALL" "0 1 2"
run_size 1.8M 192 4 "$ALL" "0 1 2"
run_size 3.2M 256 4 "$ALL" "0 1 2"
LOW="8 16 32 64 128 256 512"
run_size 61K  48  2 "$LOW" "3 4 5"
run_size 345K 96  3 "$LOW" "3 4 5"
run_size 944K 160 3 "$LOW" "3 4 5"
