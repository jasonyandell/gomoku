#!/bin/bash
# One cell of the 2026-12-27 match: the 9x9 derby champion against Rapfi, 20 random
# four-stone openings, each played from both sides (40 games).
#   scripts/derby_champ_vs_rapfi_9x9.sh SIMS RAPFI_MS OUT_DIR
# The four cells (SIMS 100 or 400, RAPFI_MS 100 or 1000) meet the same 20 openings.
# Fixed before the first scored game: seed 20261227, no FPU reduction, no tree reuse, no finisher.
set -euo pipefail
SIMS=$1 MS=$2 OUT=$3
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MAIN="${GOMOKU_REPO:-$HOME/code/gomoku}"
CELL="s$SIMS-r$MS"
export GOMOKU_DEVICE=cpu OMP_NUM_THREADS=1 GOMOKU_BOARD_SIZE=9 RAPFI_LOG_DIR="$OUT/engine-$CELL"
mkdir -p "$OUT"
cd "$ROOT"
exec "$HOME/code/mk5-main/scripts/cpu-slot" --threads 5 --timeout 1500 -- \
  .venv/bin/python scripts/eval_vs_rapfi.py --rapfi "$ROOT/scripts/run-rapfi" \
  --checkpoint "$MAIN/sweep_runs/derby_champ/_peaks/champ/peak.pt" \
  --sims "$SIMS" --timeouts "$MS" --n-games 40 --random-opening-moves 4 --seed 20261227 \
  --jobs 5 --out "$OUT/$CELL.jsonl" --games-out "$OUT/$CELL-games.jsonl"
