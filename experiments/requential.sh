#!/usr/bin/env bash
# Requential epiplexity (with prequential from the same run) for three model sizes,
# each with a shuffled-action control.
set -euo pipefail
export SCRIPT=estimation.requential BINS="${BINS:-8 16 32 64 128 256 512 1024 2048}" SEEDS="${SEEDS:-0 1}"
for size in "29K 32 2" "106K 64 2" "607K 128 3"; do
  read label width depth <<< "$size"
  for shuffle in "" "_shuffled"; do
    OUT=results/raw/requential_$label$shuffle ARGS="--width $width --depth $depth ${shuffle:+--shuffle_actions}" \
      bash experiments/sweep.sh
  done
done
