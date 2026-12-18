#!/usr/bin/env bash
# Same model, same data, one pass. A batch of 128 / 32 / 8 gives 455 / 1822 / 7288 training steps. Seeds 6-8.
set -euo pipefail
export BINS="8 16 32 64 128 256 512 1024" SEEDS="6 7 8"
for size in "106K 64 2" "607K 128 3"; do
  read label width depth <<< "$size"
  for pair in "128 455" "32 1822" "8 7288"; do
    read batch steps <<< "$pair"
    OUT=results/raw/training_steps_${label}_$steps ARGS="--batch $batch --width $width --depth $depth" \
      bash experiments/sweep.sh
  done
done
