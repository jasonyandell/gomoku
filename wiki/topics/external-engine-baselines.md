# External Engine Baselines

> **Status: LIVE** *(2026-07-04)* — the native Rapfi-NNUE strength anchor.

This page tracks rated, runnable OSS/source-available Gomoku engines that could
be wrapped as fixed external baselines. It exists because the in-repo anchor
ladder is useful but self-contained: random, heuristic, and lookahead tell us
when a checkpoint is improving inside our 9x9 world, while a rated external
engine can tell us when the model is starting to survive contact with the
broader Gomoku engine ecosystem.

Source trail: [../sources/gomocup-external-engines-2026-05-22.md](../sources/gomocup-external-engines-2026-05-22.md).

## Status: Rapfi-NNUE NATIVE ANCHOR ONLINE (2026-06-18)

The native (non-wine) Rapfi-NNUE engine is now a **default reliable anchor** in
the panel — wine stays off (#35). This closes the #28 "broken yardstick" wound
and delivers #40.

- **There was no under-search; #28's probe hung up on the engine** *(corrected
  2026-12-26)*. #28 found that Rapfi "stops at ~depth 10 / ~500 nodes, ignores its
  time budget". Its probe sent `END` right behind `DONE`, which tells the engine to
  quit while it is thinking. Hold `END` back until it has answered and both builds
  use their time: 1.3–2.2 million positions in 5 s with the weights, 5.5–7.4 million
  without. (Just closing the input is harmless; only `END` cuts it off.) So the
  weightless classical build was a *weaker* opponent, not a shallow one, and
  the June time tiers were real tiers. **With the mix9svq NNUE config it searches to
  its full budget** — verified live: a 5s move reached **Depth 32, 2.0M nodes,
  4105ms of a 4970ms budget**, found a forced mate (+M25), **single-threaded**
  (`default_thread_num = 1`, Gomocup-legal), ~487K nps. Time-control tiers are
  now REAL.
- **NNUE loads natively, no wine:** `mix9svq nnue: weight loaded in 15ms` from
  `engines/rapfi/config.toml` (the committed NNUE config). Pure arm64 Mach-O.
- **Weights = Rapfi's `Networks` submodule**, byte-identical (sha256-verified):
  `mix9svq/{freestyle_bsmix,standard_bs15,renju_bs15_black,renju_bs15_white}.bin.lz4`
  + `classical/model210901.bin`. `build_rapfi.sh` now inits the submodule and
  copies them next to the binary. Weights (~50MB `.lz4`) are **gitignored** like
  the binary; **`config.toml` IS committed** (it defines the anchor).
- **Wrapper:** `scripts/run-rapfi` (tracked) → installed to
  `~/.cache/gomocup/bin/run-rapfi`; `exec pbrain-rapfi --config <abs config> gomocup`.
  Rapfi resolves weights relative to the **config-file dir**, so the absolute
  `--config` path is cwd-independent. The wrapper hard-errors (exit 9) if the
  binary or config is missing (so a weightless run can't silently masquerade as
  the anchor).
- **Registered:** `scripts/panel_tournament.py::_NATIVE_ENGINES`
  `= [("rapfi", …/run-rapfi)]` — joins the default field with NO wine opt-in.
- **Coord orientation verified UNMIRRORED:** `coord_conversion_mode = "none"`
  (the Piskvork-correct value — see *Official tournament config* below). Confirmed
  on a forced-block tactic both horizontally (opponent four, left end blocked →
  saving block `8,4`) and vertically (`4,8`), so neither axis is mirrored.
  Guarded by `tests/test_rapfi_native.py` (skips when the artifact is absent).
- **Driven through our own client:** `gomoku/external_engine.py` (`START`/`INFO
  timeout_turn`/`RESTART`+`BOARD`) drives it unchanged; Rapfi honors
  `timeout_turn` (used 4105ms of 5000ms). End-to-end smoke returns a legal move.

### Below 13×13 there is no neural net (2026-12-27)

On boards of 9 to 12, Rapfi with our `config.toml` prints `Evaluator mix9svq disabled: no
compatible weight config found.` None of the shipped weight files covers those sizes; 13, 14
and 15 load `mix9svqfreestyle_bsmix`. On 9×9 the engine plays on its classical pattern
scores (`model210901.bin`) with a full search, 1–2.5 million positions in a second.
- **So every 9×9 "Rapfi-NNUE" score in this repo is a score against classical Rapfi**, and
  no 9×9 score can be against anything stronger from these files.
- `config.toml` still matters there: it picks the pattern file and the search settings.
  June's 9×9 cert ran on the engine's built-in ones. The two searched differently on 12
  of 12 test positions (200K nodes each); which plays better was not measured.

**The 9×9 derby champion against it (2026-12-27):** four cells of 40 games on the same 20
openings of four random stones, each from both sides. No FPU reduction, tree reuse or finisher.

| our sims | Rapfi per move | as black W-L-D | as white W-L-D | score |
|---|---|---|---|---|
| 100 | 100 ms | 3-8-9 | 0-20-0 | 19% |
| 100 | 1000 ms | 5-4-11 | 0-18-2 | 29% |
| 400 | 100 ms | 6-3-11 | 0-15-5 | 35% |
| 400 | 1000 ms | 6-5-9 | 0-15-5 | 32% |

**It lost, and it lost as white:** 0 wins, 68 losses, 12 draws, where Rapfi as white from the
same openings had 20 wins, 20 losses, 40 draws. The champion had the better of no
opening in any cell. Twenty openings are too few to rank the cells. Evidence and commands: TRAINING_WIKI 2026-12-27.

### Official tournament config (faithfulness audit, 2026-06-18)

We run Rapfi as faithfully to the real Gomocup competition engine as possible
WITHOUT modifying it (verified against the upstream repo + Networks submodule):
- **Net:** `mix9svq` is the LATEST and sole NNUE (upstream deleted the older
  mix9/mix9lite weights); it is the net Rapfi **won Gomocup 2024 AND 2025** with.
  The `freestyle` weight is the right one for our freestyle game. No stronger net
  exists to add.
- **No opening book / database:** Rapfi competes as a PURE search+NNUE engine.
  The `yixindb` database is an off-by-default Yixin-GUI analysis feature; no `.db`
  ships and competition play uses none. `enable_by_default = false` — correct.
- **Single-thread + 32MB TT** (`default_thread_num = 1`, `default_tt_size_kb =
  32768`) are Rapfi's own shipped defaults and satisfy the Gomocup single-core
  rule. Not enlarged (faithful).
- **Config = canonical tournament config**, not the gomocalc web-GUI preset. The
  committed `config.toml` previously matched `gomocalc-mix9svq.toml`; the only two
  strength/protocol-relevant differences from Rapfi's canonical `config.toml` were
  switched to the tournament values: `coord_conversion_mode = "none"`
  (Piskvork-correct, vs gomocalc's display flip) and `advanced_stop_ratio = 0.9`
  (vs gomocalc's earlier-stopping 0.75). The 0.9 ratio lets the engine use ~90%
  of its turn budget like the competition engine does — verified: a 5s move now
  uses 4971ms / 2.4M nodes (was 4105ms / 2.0M at 0.75). Both are dhbloo's own
  official values; the engine binary/weights are untouched.

**First champion contact (2026-06-18):** `eval502` vs Rapfi @5s/move single-thread,
n=24, via the #30 panel harness → **5W-19L-0D (20.8%)**; **black 5-7 (42%), white
0-12 (0%)** — the whole shortfall is the white-side defense gap (#33/#37), the
strongest evidence yet for the #37 degeneration hypothesis and the strong-attacker
diagnostic the #49 instrument needed. NOT compute-matched (Rapfi 5s vs our net
~0.4s @ sims=400). Full provenance: `TRAINING_WIKI.md` 2026-06-18; synthesis:
[white-side-defense-plan.md](white-side-defense-plan.md) §1B.2 (2026-06-18).

Still open (do not over-claim the absolute number yet): balanced openings
(swap2, #22) — freestyle is a first-player win, so half of "wins" are the
black-side forced win; and the *effective* single-thread strength under our
exact harness must be MEASURED, not assumed equal to the published ~2625
(multi-thread, tournament-condition) rating (#35). Rapfi is now a TRUSTWORTHY
RELATIVE anchor past the ~1700 ladder ceiling; absolute calibration is the next
step. Refs #40, #28, #35.

## Status: Rapfi BUILT + RUNS + accepts START 9 (2026-05-24)

PRACTICALITY VERDICT: **YES**. Rapfi builds and runs as a 9x9 freestyle
yardstick on the M5 Max, and the eval wrapper is implemented and smoke-tested.

- Build: shallow-cloned `dhbloo/rapfi@6e0a132`, `brew install cmake ninja`,
  configured with the `arm64-clang-NEON-DOTPROD` CMake preset (M5 Max has
  `hw.optional.arm.FEAT_DotProd=1`), built with ninja in ~seconds. Binary is
  `pbrain-rapfi` (Mach-O arm64, ~1.9MB).
- 9x9 fit: source `gomocup.cpp` accepts any `5 <= size <= MAX_BOARD_SIZE`
  (MAX_BOARD_SIZE = 22). `START 9` → `OK`; empty-board `BEGIN` → `4,4` (center,
  legal). `START 4` → `ERROR Unsupported board size!` (confirms the smoke is
  meaningful). So 9x9 is supported at the source level, not just "recommended".
- Weights: Rapfi has a built-in **internal classical config** (`internalConfig.cpp`,
  `model_type` 1/2) — it runs with **zero external weight files**. The stronger
  NNUE path needs the `Networks` submodule (mix9svqfreestyle_bsmix.bin.lz4, ~10MB)
  + `--config Networks/config-example/gomocalc-mix9svq.toml`; that is a future
  strength lever, not required for a working yardstick.
- Wrapper: `external:cmd=...,timeout_ms=...,label=...` player spec in
  `gomoku.match`, implemented in `gomoku/external_engine.py`. Encodes
  `state.board[0]` (side-to-move = the engine) as field 1, `board[1]` as field 2;
  protocol coords are X=col, Y=row. Skips `MESSAGE`/`DEBUG` chatter; validates
  the reply is empty + in-range; raises on illegal/out-of-range/EOF.
- Eval path: `scripts/eval_vs_rapfi.py` runs a checkpoint vs Rapfi at several
  timeout tiers (difficulty tiers), color-alternated, writing JSONL with explicit
  provenance (engine, build ref, timeout, board size, rule, wrapper version).
- Reproducible build: `engines/rapfi/build_rapfi.sh` (binary + the 88MB source
  clone are gitignored; `BUILD_COMMIT.txt` + the build script are tracked).
- Smoke result: WL5 seed model (sims=100) vs rapfi(timeout=100ms), 4 games,
  color-alternated → 2W-0L-2D (75%). Same at timeout=1000ms in a 4-game sample.
  Note: at low time controls with the internal classical config Rapfi is weak;
  pushing it stronger likely needs the NNUE weights (follow-up).

EVAL-ONLY. Do not mix Rapfi into self-play training.

## Current Recommendation

Start with **Rapfi** as the first external baseline.

Why:
- It is the cleanest combination of high external rating, strong current
  maintenance, source availability, explicit GPL-3.0 licensing, Piskvork
  protocol support, and vectorized build paths.
- Gomocup's best-version freestyle table lists Rapfi 0.34.05 at Elo 2625.
  Gomocup 2025 downloads list Rapfi 2025 as the first-place engine.
- The Rapfi README says the engine benefits from x86 vector instructions and
  documents an ARM64 NEON build path, which matters on the M5 Max.
- It is strong enough that low time controls can probably create several useful
  local difficulty tiers without changing engines.

Treat the Gomocup Elo as provenance, not a direct 9x9 label. The tournament
ratings come from Gomocup rules, boards, openings, and time controls. Our local
question is narrower: "what does checkpoint X score against Rapfi at local time
control Y on 9x9 freestyle?"

## Candidate Tiers

| Candidate | External signal | OSS/source status | Fit for this repo |
|---|---:|---|---|
| Rapfi | Freestyle Elo 2625; Gomocup 2025 first place | GPL-3.0, C++ source, Piskvork, ARM64 NEON | First target. Smoke `START 9`, then build time-control tiers. |
| AlphaGomoku(MK) | Freestyle Elo 2256; Gomocup 2025 second place | GPL-3.0, C++ source, OpenCL-capable releases | Second target. Strong neural/MCTS style, heavier build/runtime surface. |
| KataGomo | Freestyle Elo 2254 for 2021 release | KataGo-derived public source | Research target. Useful conceptual contrast; may be less plug-and-play. |
| SlowRenju | Freestyle Elo 1857 | GPL-3.0, C++ source, protocol, board sizes 5-20 | Good medium-strength anchor if Rapfi is too strong or too slow. |
| Pela/Piskvork | Freestyle Elo 1499 | GPL C++ source via Piskvork surface | Good weaker historical anchor; probably easier than modern engines. |
| Chis | Freestyle Elo 1448 | MPL-2.0 C++ source | Possible mid-low source-licensed anchor. |
| Carbon | Freestyle Elo 1670 | Source available; Gomocup calls it open source | Check license/build before relying on it as strict OSS. |
| PentaZen | Freestyle Elo 2143 | Source available; license unclear in this pass | Interesting strength, but hold for strict OSS until license is verified. |
| JAX | Gomocup 2025 third place; CPU/CUDA/TensorRT note | No source/license trail found | Do not use for this OSS harness yet. |

## Wrapper Shape

The common integration surface should be a Piskvork/Gomocup protocol player.
That should become a new player spec in `gomoku.match`, something like:

```text
external:cmd=/path/to/pbrain-rapfi,timeout_ms=50,label=rapfi50
```

Implementation sketch:
- Spawn the engine as a subprocess with pipes.
- Send `START 9`; fail fast if the engine rejects the board size.
- Send `INFO rule 0` for freestyle and `INFO timeout_turn <ms>` to create
  local difficulty tiers.
- For each pick, send `BOARD`, every occupied coordinate, and `DONE`, then
  parse the engine's `X,Y` reply.
- Because `GameState` is canonical, `state.board[0]` is the player to move.
  When the external picker is called, that player is the engine, so encode
  `board[0]` as field `1` and `board[1]` as field `2`.
- Validate the returned coordinate is empty and in range before applying it.
- Keep the eval worker JSONL fields explicit: engine name, source URL,
  downloaded/build commit or release, timeout, board size, rule, and wrapper
  version.

The first implementation can be eval-only. Do not mix external engines into
self-play training until the eval wrapper has stable smoke tests, reproducible
results, and clear time-control labels.

## First Smoke Plan

1. Build Rapfi locally for ARM64 NEON or download a compatible release if one
   exists for this machine.
2. Run a protocol smoke:
   - `START 9`
   - `INFO rule 0`
   - `INFO timeout_turn 50`
   - empty-board `BEGIN` or `BOARD`/`DONE`
   - verify the reply is a legal 9x9 coordinate.
3. Add `external` player support and a tiny fake-protocol engine test.
4. Run `random/heuristic/lookahead2/model` against `rapfi:timeout=10,50,100`
   as local calibration, with color alternation and enough games to avoid
   single-digit noise.
5. Only then consider adding AlphaGomoku(MK), SlowRenju, and Pela/Chis as
   additional external anchors.
