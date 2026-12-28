#!/bin/bash
# Roster 0200. Use a fresh absolute OUT outside the worktree. Add "tail" to
# BOTH commands to include the optional 10% treatment in the same run.
#   bash scripts/tail_subsample_ab_15x15.sh train OUT [tail] [--seed N]
#   bash scripts/tail_subsample_ab_15x15.sh match OUT [tail]
#   .venv/bin/python scripts/tail_subsample_ab_report.py OUT
set -euo pipefail
export GOMOKU_BOARD_SIZE=15 GOMOKU_DROP_OPENERS=0,1,3,4,5,6,7,8 PYTORCH_ENABLE_MPS_FALLBACK=1
cd "$(dirname "$0")/.."
SLOT="$HOME/code/mk5-main/scripts/cpu-slot"
OUT=${2:?supply an absolute run directory}
[[ "$OUT" = /* ]] || exit 2
ARMS=(rails-v0 rails-v0-play)
seed_args=()
if [[ "${3:-}" == tail ]]; then ARMS+=(rails-v0-tail); fi
case "${3:-}" in
  tail) seed_args=("${@:4}") ;;
  --seed) seed_args=("${@:3}") ;;
  "") ;;
  *) exit 2 ;;
esac

case "$1" in
train)
  if (( ${#seed_args[@]} )); then
    [[ ${#seed_args[@]} == 2 && ${seed_args[0]} == --seed && ${seed_args[1]} =~ ^[0-9]+$ ]] || exit 2
  fi
  mkdir -p "$OUT"
  mkdir "$OUT/sweep_runs"
  printf '%s\n' "${ARMS[@]}" > "$OUT/arms"
  pids=()
  for arm in "${ARMS[@]}"; do
    mkdir "$OUT/wandb-$arm"
    WANDB_MODE=offline WANDB_DIR="$OUT/wandb-$arm" \
      "$SLOT" --threads 2 --timeout 4700 -- .venv/bin/python scripts/run_sweep.py \
      --cell "$arm" --foreground --keep-last-n 900 --max-wall-secs 4200 --run-base "$OUT" ${seed_args[@]+"${seed_args[@]}"} > "$OUT/$arm.log" 2>&1 &
    pids+=($!)
  done
  failed=0
  for p in "${pids[@]}"; do wait "$p" || failed=1; done
  for arm in "${ARMS[@]}"; do
    grep -q 'tearing down cell .*trainer exited' "$OUT/$arm.log" || failed=1
    grep -q 'stop.*max-wall-secs 4200 after epoch' "$OUT/sweep_logs/$arm/trainer.log" || failed=1
  done
  exit "$failed"
  ;;
match)
  diff "$OUT/arms" <(printf '%s\n' "${ARMS[@]}")
  "$SLOT" --threads 1 --timeout 300 -- .venv/bin/python scripts/tail_subsample_ab_report.py "$OUT" --prepare
  while read -r steps; do
    for ((i=1; i<${#ARMS[@]}; i++)); do
      a=${ARMS[i]} b=${ARMS[i-1]}
      result="$OUT/$a-vs-$b-$steps.json"
      if [ ! -s "$result" ]; then
        "$SLOT" --threads 1 --timeout 1200 -- .venv/bin/python -m gomoku.arena \
          "model:checkpoint=$OUT/ema-$a-$steps.pt,sims=100" vs "model:checkpoint=$OUT/ema-$b-$steps.pt,sims=100" \
          --n-games 400 --random-opening-moves 4 --seed 0 --json > "$result.tmp"
        mv "$result.tmp" "$result"
      fi
    done
  done < "$OUT/steps"
  ;;
*) exit 2 ;;
esac
