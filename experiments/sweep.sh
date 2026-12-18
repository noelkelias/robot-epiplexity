#!/usr/bin/env bash
# Run one training script over bin counts x seeds, spread over all visible GPUs.
# Finished runs (an existing JSON) are skipped, so a sweep can be restarted.
#
#   OUT      results folder, e.g. results/raw/model_size_106K   (required)
#   BINS     bin counts                                         (default 8 ... 512)
#   SEEDS                                                       (default 0 1 2)
#   ARGS     extra arguments for the training script
#   SCRIPT   python module to run                              (default estimation.train)
#   PER_GPU  runs at a time on each GPU                        (default 1)
set -euo pipefail
: "${OUT:?set OUT}"
BINS="${BINS:-8 16 32 64 128 256 512}"
SEEDS="${SEEDS:-0 1 2}"
ARGS="${ARGS:-}"
SCRIPT="${SCRIPT:-estimation.train}"
PER_GPU="${PER_GPU:-1}"
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
[ "$NGPU" -gt 0 ] || NGPU=1
mkdir -p "$OUT" logs

i=0
jobs=()
for seed in $SEEDS; do
  for bins in $BINS; do
    [ -f "$OUT/bins${bins}_seed${seed}.json" ] && continue
    jobs+=("$bins $seed $((i % NGPU))")
    i=$((i + 1))
  done
done
[ ${#jobs[@]} -eq 0 ] && { echo "$OUT: all runs done"; exit 0; }
echo "$OUT: ${#jobs[@]} runs on $NGPU GPU(s)"

run() {  # bins seed gpu
  local log="logs/$(basename "$OUT")_bins$1_seed$2.log"
  CUDA_VISIBLE_DEVICES=$3 python -m "$SCRIPT" --bins "$1" --seed "$2" --out "$OUT" $ARGS > "$log" 2>&1 \
    && echo "done bins=$1 seed=$2" || { echo "FAILED bins=$1 seed=$2 (see $log)"; tail -5 "$log"; }
}
export -f run
export OUT ARGS SCRIPT
printf '%s\n' "${jobs[@]}" | xargs -P $((NGPU * PER_GPU)) -L 1 bash -c 'run $0 $1 $2'
