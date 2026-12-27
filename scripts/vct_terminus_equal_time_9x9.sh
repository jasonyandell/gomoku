#!/bin/bash
# VCT-terminus against its control at equal training time on 9x9 (issue #119).
#   scripts/vct_terminus_equal_time_9x9.sh train JULY_TREE SEED.pt OUT_DIR
#   scripts/vct_terminus_equal_time_9x9.sh match OUT_DIR
#
# Fixed before the first new epoch (2026-12-27):
# - Training clock, from July's wandb timelines (epoch gaps over 30 s, the restarts, left out):
#   control 7cu4ho9w e500 = 2506 s; terminus cc0fy0ao e500 = 1137 s, 2.3 s per epoch at the end.
#   The missing 1369 s are about 600 epochs, so THE net is e1100. Seconds on today's busy
#   machine are not July's seconds, so e800 to e1300 are kept too, as a sensitivity check only.
# - JULY_TREE is a worktree at 0a39ed6, the code that trained both July nets.
# - SEED.pt is July's terminus epoch0500.pt without its wandb id (never write to July's run).
#   July's replay buffer is gone: the buffer starts empty, unlike July's own e100 restart.
# - Matches: EMA weights, 100 sims, 200 openings of four random stones, both colors, seed 0
#   (the openings of the 2026-12-26 replays). The e500 pair is replayed first and must
#   give 147-221-32 again or something near it.
# - Primary score: e1100 bare against control e500 bare. 55% or more: the terminus wins at equal
#   time. 45% or less: it loses. Between: level at this resolution (about 5 points either way).
set -euo pipefail
export GOMOKU_BOARD_SIZE=9 PYTORCH_ENABLE_MPS_FALLBACK=1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MAIN="${GOMOKU_REPO:-$HOME/code/gomoku}"
SLOT="$HOME/code/mk5-main/scripts/cpu-slot"

case "$1" in
train)
  TREE=$2 SEED=$3 OUT=$4
  mkdir -p "$OUT/snapshots"
  CK="$TREE/sweep_runs/vctsci-terminus/checkpoints"
  # The trainer keeps only its last three epoch files: copy each hundredth aside.
  ( while sleep 1; do
      for e in 0600 0700 0800 0900 1000 1100 1200 1300; do
        [ -f "$CK/epoch$e.pt" ] && [ ! -f "$OUT/snapshots/e$e.pt" ] && sleep 1 &&
          cp "$CK/epoch$e.pt" "$OUT/snapshots/e$e.pt"
      done
    done ) & KEEPER=$!
  trap 'kill $KEEPER' EXIT
  cd "$TREE"
  # nice 0: niced workers would starve on a busy Mac while the trainer waits on the GPU,
  # and the net would see fewer games per epoch than July's did.
  export WANDB_MODE=offline
  "$SLOT" --threads 6 --timeout 5400 --nice 0 -- .venv/bin/python scripts/run_sweep.py \
    --cell vctsci-terminus --foreground --epochs 800 --resume "$SEED"  # 800 more: e1300
  sleep 3
  ;;
match)
  OUT=$2
  cd "$ROOT"
  T5="$MAIN/sweep_runs/vctsci-terminus/checkpoints/worker_weights.pt"
  C5="$MAIN/sweep_runs/vctsci-control/checkpoints/worker_weights.pt"
  CH="$(echo "$HOME"/.cache/huggingface/hub/models--jasonyandell--gomoku-9x9/snapshots/0d2940d5*/model.pt)"
  game() {  # NAME A B
    [ -s "$OUT/$1.json" ] && return
    "$SLOT" --threads 2 --timeout 1800 -- .venv/bin/python -m gomoku.arena \
      "model:checkpoint=$2" vs "model:checkpoint=$3" \
      --n-games 400 --random-opening-moves 4 --seed 0 --json > "$OUT/$1.tmp"
    mv "$OUT/$1.tmp" "$OUT/$1.json"
  }
  F=vct_finish=50
  ema() { echo "$OUT/ema-e$1.pt"; }
  for f in "$OUT"/snapshots/e????.pt; do
    e=$(basename "$f" .pt); e=${e#e}
    [ -f "$(ema "$e")" ] || .venv/bin/python scripts/ema_weights.py "$f" "$(ema "$e")"
  done
  T=$(ema 1100)
  # Four at a time: MCTS leaves the GPU mostly idle, and no match depends on another.
  game e0500-control "$T5,sims=100" "$C5,sims=100" & p1=$!
  game e1100-control "$T,sims=100" "$C5,sims=100" & p2=$!
  game e1100fin-control "$T,sims=100,$F" "$C5,sims=100" & p3=$!
  game e1100fin-controlfin "$T,sims=100,$F" "$C5,sims=100,$F" & p4=$!
  for p in $p1 $p2 $p3 $p4; do wait $p; done
  game e1100-champion "$T,sims=100" "$CH,sims=100" & p1=$!
  game e1100fin-champion "$T,sims=100,$F" "$CH,sims=100" & p2=$!
  game e1100-e0500 "$T,sims=100" "$T5,sims=100" & p3=$!
  game e0800-control "$(ema 0800),sims=100" "$C5,sims=100" & p4=$!
  for p in $p1 $p2 $p3 $p4; do wait $p; done
  game e0900-control "$(ema 0900),sims=100" "$C5,sims=100" & p1=$!
  game e1000-control "$(ema 1000),sims=100" "$C5,sims=100" & p2=$!
  for p in $p1 $p2; do wait $p; done
  [ -f "$(ema 1300)" ] || { echo "e1300 is not trained yet: run match again later"; exit 0; }
  game e1200-control "$(ema 1200),sims=100" "$C5,sims=100" & p1=$!
  game e1300-control "$(ema 1300),sims=100" "$C5,sims=100" & p2=$!
  for p in $p1 $p2; do wait $p; done
  ;;
esac
