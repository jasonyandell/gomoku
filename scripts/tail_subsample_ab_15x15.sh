#!/bin/bash
# Tail subsampling against its control: 15x15, idx-2 opening, rails-v0 (issue #118).
#   scripts/tail_subsample_ab_15x15.sh train OUT_DIR
#   scripts/tail_subsample_ab_15x15.sh match OUT_DIR
#   .venv/bin/python scripts/tail_subsample_ab_report.py OUT_DIR
#
# Fixed before the first epoch (2026-12-27):
# - Arms: cells rails-v0 (keeps every ply) and rails-v0-tail (--tail-subsample 0.1). Same seeds,
#   fresh nets, run side by side for the same 2400 s so that machine load hits both alike.
# - THE nets: EMA weights at E, the last multiple of 50 epochs that both arms reached. SGD steps
#   per epoch are fixed, so equal epochs are equal training. E-100 and E-200 are a sensitivity check.
# - Self-play numbers pool the games ingested in the last 100 epochs up to E.
# - Matches: 100 sims, 200 openings of four random stones, both colors, seed 0; bare nets.
#   Primary: tail against control. Fixed yardstick: each net against the heuristic, 100 openings.
# - The bar. All four for "it works"; 3 and 4 are the outcomes, 1 and 2 the mechanism:
#     1. tail's loss/value stays at 0.08 or more;
#     2. tail's games are at least 1.2 times as long as the control's;
#     3. tail's white share of decisive games is at least 5 points above the control's;
#     4. tail scores 55% or more head to head.
#   45% or less head to head: it hurts. Anything else: not shown at this size.
# - Known limits, said now. July's control lost white's share by epoch 330 but went under
#   loss/value 0.08 only near epoch 1880, which 2400 s will not reach: bar 1 is informative only
#   if the control fails it. And loss/value is measured on each arm's own buffer; dropping easy
#   tail plies raises it by itself, so bar 1 alone is no evidence. One seed per arm.
set -euo pipefail
export GOMOKU_BOARD_SIZE=15 GOMOKU_DROP_OPENERS=0,1,3,4,5,6,7,8 PYTORCH_ENABLE_MPS_FALLBACK=1
cd "$(dirname "$0")/.."
SLOT="$HOME/code/mk5-main/scripts/cpu-slot"
OUT=$2
ARMS="rails-v0 rails-v0-tail"

case "$1" in
train)
  mkdir -p "$OUT/snapshots"
  # The trainer keeps only its last three epoch files: copy each fiftieth aside once the next exists.
  ( while sleep 0.5; do
      for arm in $ARMS; do
        for f in "$OUT/sweep_runs/$arm/checkpoints"/epoch??[05]0.pt; do
          [ -f "$f" ] || continue
          e=$(basename "$f" .pt); e=${e#epoch}
          next=$(printf '%s/epoch%04d.pt' "$(dirname "$f")" $((10#$e + 1)))
          to="$OUT/snapshots/$arm-$e.pt"
          [ -f "$next" ] && [ ! -f "$to" ] && cp "$f" "$to"
        done
      done
    done ) & KEEPER=$!
  trap 'kill $KEEPER' EXIT
  pids=()
  for arm in $ARMS; do
    WANDB_MODE=offline WANDB_DIR="$OUT/wandb-$arm" bash -c 'mkdir -p "$WANDB_DIR"; exec "$@"' _ \
      "$SLOT" --threads 2 --timeout 2900 --nice 0 -- .venv/bin/python scripts/run_sweep.py \
      --cell "$arm" --foreground --max-wall-secs 2400 --run-base "$OUT" > "$OUT/$arm.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  ;;
match)
  last() { /bin/ls "$OUT/snapshots" | sed -n "s/^$1-\([0-9]*\)\.pt$/\1/p" | sort -n | tail -1; }
  a=$(last rails-v0) b=$(last rails-v0-tail)
  E=$((10#$a < 10#$b ? 10#$a : 10#$b))
  echo "$E" > "$OUT/E"
  ema() {  # ARM EPOCH
    local e; e=$(printf %04d "$2")
    [ -f "$OUT/ema-$1-$e.pt" ] || .venv/bin/python scripts/ema_weights.py "$OUT/snapshots/$1-$e.pt" "$OUT/ema-$1-$e.pt"
    echo "$OUT/ema-$1-$e.pt"
  }
  game() {  # NAME N_GAMES A B
    [ -s "$OUT/$1.json" ] && return
    "$SLOT" --threads 1 --timeout 1200 -- .venv/bin/python -m gomoku.arena "$3" vs "$4" \
      --n-games "$2" --random-opening-moves 4 --seed 0 --json > "$OUT/$1.tmp"
    mv "$OUT/$1.tmp" "$OUT/$1.json"
  }
  pids=()
  for e in $E $((E - 100)) $((E - 200)); do
    t=$(ema rails-v0-tail "$e") c=$(ema rails-v0 "$e")
    game "tail-control-$e" 400 "model:checkpoint=$t,sims=100" "model:checkpoint=$c,sims=100" & pids+=($!)
    [ "$e" = "$E" ] || continue
    game "tail-heuristic-$e" 200 "model:checkpoint=$t,sims=100" heuristic & pids+=($!)
    game "control-heuristic-$e" 200 "model:checkpoint=$c,sims=100" heuristic & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  ;;
esac
