# VCT-terminus self-play — the 9×9 A/B result (#100)

> **Status: HISTORICAL — RESULT** *(2026-06-30; head-to-head replayed and corrected 2026-12-26;
> equal training time played 2026-12-27)*:
> **VCT-terminus self-play trains faster per epoch, but at equal training time the net it makes is no
> better than its control.** The net fixed in advance scores 170-169-61 (50.1% of 400 games), level by
> the bar set beforehand; the six nets around it average 47%, so slightly behind is the likelier truth.
> A net trained to end each self-play game at the first cap50 VCT (idea-pile #11, built #98/#99)
> reaches the **same fixed-baseline strength** as a play-to-five control at **~45% of the
> wall-clock**. Head to head, from 200 random openings, it scores **41%** against that control
> (45% with the finisher) and **13%** against the frozen champion. Those are equal-epoch scores;
> [equal time](#at-equal-training-time-119-2026-12-27) is below.
>
> **What was wrong.** Until 2026-12-26 this page said "0 wins in 120 games" against the control,
> "0–40" against the champion, and "the finisher never fires". Those matches paired two
> deterministic nets from an empty board, so every "40 games" was two games, twenty times each: the
> same trap as [June's head-to-head](alphazero-lessons-15x15-gomoku.md) (§9 to §11), two weeks after
> the match tool had learned to vary openings. "Robustness loss", "attack-only specialization" and
> "collapses" were built on it.
> *(The old text: `git show 08e004d:wiki/topics/vct-terminus-selfplay-result.md`.)*

## The experiment (matched 9×9 A/B)

Two `scripts/run_sweep.py` cells, byte-identical **except the terminus**:

- `vctsci-control` — standard self-play, plays out to a real five-in-a-row.
- `vctsci-terminus` — `--vct-terminus --vct-terminus-budget 50`: each ply, one bulk-synchronous cap50
  `solve_vct_mega_bb` across the whole wave ends any game whose side-to-move has a forced VCT, recording
  the oracle's one-hot winning move + exact terminal value (#98).

Both cloned from `derby-v9-small` (fresh seed-0 champion-recipe twin: 64×4, 100 sims, `global_pool`,
`ema_tau=0.99`, `sgd-steps-per-epoch 64`) with three **matched** deviations: **no `--gumbel-root`** (the
terminus code raises `NotImplementedError` on gumbel+terminus), **no `--vcf-teacher`** (VCF ⊆ VCT so the
terminus preempts it + it doubles the per-ply Metal solve), `--value-discount 0.98` kept on both.
`n_workers=4` (this recipe's trainer is non-blocking async at a fixed 64-SGD-step cadence, so 8 workers
just add Metal co-tenancy on the terminus solver without feeding the fixed-cadence trainer).

Grown by `--resume` (warm buffer, same wandb timeline): fresh 0→100 (smoke), then to **e500**.
**Epoch = SGD-step-matched** (64 steps/epoch, non-blocking ingest → the trainer cycles decoupled from
generation; "100 epochs" is 6 400 SGD steps). wandb: terminus `cc0fy0ao`, control `7cu4ho9w` (project
`gomoku`).

## Training dynamics

| | terminus | control |
|---|---|---|
| self-play plies (cold → e500) | 36 → **9.1** | 34 → 11.8 |
| wall/epoch (steady) | **~2.1 s** | ~4.7 s |
| buffer fills to 1.5 M by | ~e50 | ~e15 |
| pl / vl @ e500 | 2.35 / 0.055 | 1.89 / 0.030 |
| internal EMA elo @ e500 | **1366** | 1347 |

- Both **fast-attack-narrow** (plies collapse); the terminus harder/earlier — it is *directly rewarded for
  reaching a VCT as fast as possible*, so it converges to ~ply 9. By the launch-runbook's balanced-baseline
  test the collapse looks *healthy* (all three rungs h/la2/la4 climb together, not one-trick); the
  difference shows up head-to-head.
- **Strength climbs only in the EXTENDED epochs.** Raw internal elo sat at ~389 through e100, then broke
  out (terminus 389→1366; control 603→1347). **100 epochs was pure smoke** — the whole result needed ≥500.
- **Throughput win (real, holds):** the terminus reaches *equal* fixed-baseline strength at **~45% of the
  control's wall-clock** — shorter games ⇒ less generation + ingest/augment work per epoch.

## Eval methodology — the EMA-weights gotcha (reusable)

`worker_weights.pt` holds the **EMA (averaged) weights** — what self-play AND the internal eval use ("the
model"). `load_checkpoint(epochNNNN.pt)` returns the RAW `model_state_dict`, which under `ema_tau=0.99` on
sharp short-game training is **dramatically weaker** (terminus **6%** vs heuristic on RAW vs **~68%** on
EMA). The first eval pass used the epoch checkpoint and made the terminus look like a 6% net.
**Lesson: eval the EMA (`worker_weights.pt`), never the epoch checkpoint's raw state_dict** — the gap is
largest exactly for aggressive/short-game recipes where EMA smoothing does the most work.

## Fixed baselines (EMA, n=40, `scripts/vctsci_finisher_eval.py`) — the transitive ruler

| net (config) | heuristic | la2 | la4 |
|---|---|---|---|
| terminus raw | 66% | 81% | 49% |
| terminus **+finisher** | 66% | 81% | **61%** |
| control raw / +finisher | 80% | 75% | 38% |
| champion raw | 62%\* | 75%\* | 61%\* |

- **Finisher lift is concentrated at the top:** terminus **+12.5% vs la4** (rescues fumbled conversions),
  ~0 vs heuristic/la2 (already converts), control ~0 everywhere. The finisher helps *only* vs the strongest
  opponent the net can still out-attack.
- **Fixed baselines saturate** for strong nets — heuristic/la2 draw heavily (control 20-0-20 vs la2), so
  they cap out and stop discriminating. \*The champion's "low" 62% is **draw-saturation, not weakness** (it
  scores 80% against the control over 400 varied games). **Corollary: at this strength on 9×9 the fixed baselines are a coarse
  ruler — gate on H2H.**
- terminus ≈ control on fixed baselines (terminus better vs la2/la4-with-finisher, control better vs
  heuristic) — a **near-tie**, at ~half the terminus's wall-clock.

## Head-to-head (replayed 2026-12-26 from varied openings)

EMA weights, 100 sims, 200 openings of four random stones, each played with both colors. July's
column is what its 40 games amounted to: one result per color.

| matchup | July (2 games) | replay, 400 games (w-l-d) | score | as black | as white |
|---|---|---|---|---|---|
| terminus vs **control** | 25% | 147-221-32 | **41%** | 97-83-20 | 50-138-12 |
| terminus+finisher vs control | 25% | 170-207-23 | 45% | 112-75-13 | 58-132-10 |
| terminus+finisher vs control+finisher | 25% | 150-235-15 | 39% | 107-82-11 | 43-153-4 |
| terminus vs **champion** | not played | 38-334-28 | 13% | 34-146-20 | 4-188-8 |
| terminus+finisher vs champion | 0% | 53-323-24 | 16% | 40-142-18 | 13-181-6 |
| terminus+finisher vs champion+finisher | 0% | 50-329-21 | 15% | 40-144-16 | 10-185-5 |
| **champion** vs control (calibration) | 100% | 270-27-103 | 80% | 169-3-28 | 101-24-75 |

- **The order stands:** champion ≫ control > terminus. The size of the second step does not.
- **The finisher does fire:** 48 times in 40 games against the control and 8 times in 40 against the
  champion (July counted 0 and 0). The net reaches forced wins against a net that defends, now and
  then even against the champion.
- **In its own kind of position it is level with the control:** 175-201-24 from openings of six moves
  drawn from the nets' own preferences (6 openings to 12 won from both sides). Most of the gap comes
  from openings unlike its training games.

## At equal training time (#119, 2026-12-27)

**The clock.** July's wandb timelines, restarts left out (epoch gaps over 30 s): the control's 500
epochs took **2,506 s**, the terminus's took **1,137 s**. The missing 1,369 s are about 600 epochs at
July's 2.3 s an epoch, so the terminus net was resumed from e500 to **e1100**. Net, score and
thresholds were fixed before the first new epoch (`scripts/vct_terminus_equal_time_9x9.sh`):
55% or more a win, 45% or less a loss, between them level.

**The matches.** EMA weights, 100 sims, 200 openings of four random stones, both colors, seed 0.
400 games each, 400 different. The e500 replay came out 147-221-32 again, to the game.

| matchup | w-l-d | score | as black | as white |
|---|---|---|---|---|
| terminus **e1100** vs control e500 (the primary score) | 170-169-61 | **50.1%** | 112-56-32 | 58-113-29 |
| e1100+finisher vs control | 194-153-53 | 55% | 125-46-29 | 69-107-24 |
| e1100+finisher vs control+finisher | 174-192-34 | 48% | 120-61-19 | 54-131-15 |
| e1100 vs champion | 36-288-76 | 18.5% | 29-118-53 | 7-170-23 |
| e1100+finisher vs champion | 44-281-75 | 20% | 33-115-52 | 11-166-23 |
| e1100 vs terminus e500 | 232-148-20 | 60.5% | 143-43-14 | 89-105-6 |

**How much hangs on the clock.** The same match for the nets around e1100:

| terminus epoch | 500 | 800 | 900 | 1000 | **1100** | 1200 | 1300 |
|---|---|---|---|---|---|---|---|
| score vs control | 41% | 47% | 44% | 49% | **50%** | 47% | 43% |

So e1100 is the best of the six, by luck or not. From e800 to e1300 together it is 954-1118-328, **46.6%** of
2,400 games on the same 200 openings, and no net is ahead. The curve does not climb either: e1300 scores
about what e500 did. More epochs were not going to turn this around.

**Three things that were not July.**
- *Slower seconds.* The Mac was busy (load 20 to 100), and the 600 epochs took 2,722 s. Counted in
  that day's seconds, 1,369 s ends at e854, where the nets score 44 to 47%. The control never ran on
  the busy Mac, so parity is counted in July's seconds.
- *More games per epoch.* The slowed trainer gave the workers time for 247 games an epoch against
  July's 163. e1100 has seen 229,424 games; July's pace would have given about 179,000 (the control
  had 312,208 at e500). That favors the terminus net, if anything.
- *An empty buffer.* July's replay buffer is gone, so e501 started with none. It was full again by
  e601.

One training run a side: the interval of about 5 points covers the games, not another seed.

## What it means (rewritten 2026-12-26, equal time added 2026-12-27)

- **Both predictions were too bold.** Jason expected terminus+finisher to crush the control and
  Claude leaned the same way. It scores 45%, on less than half the training time.
- **The weak side is White.** As Black the terminus net is ahead of the control, as White it is far
  behind. That fits July's explanation (a net whose games all end at the first forced win sees
  little defense), and nobody has tested the cause.
- **Equal time narrows the gap and does not turn it.** The extra epochs bring the net to level at best
  (e1100), about 47% on average, and it does not keep climbing. As a way to a stronger 9×9 net in the same time, idea #11
  gives nothing we can measure.
- **White is still the weak side.** At e1100 it scores 36% against the control (28% at e500);
  black scores 64% (54%).

## Rapfi coda (for giggles)

`champion+finisher vs Rapfi@50ms` (9×9, `run-rapfi`; classical, since the NNUE starts at 13×13): **0W-0L-20D — 20 straight
draws**, from an empty board; how many of the 20 were different games was not recorded. The champion can't
break through and never loses. On a 9×9 board sound defense walls the game off: it's drawish at this level.
From 20 varied openings another 9×9 net, the derby champion without a finisher, scored 0 wins, 68 losses
and 12 draws as white ([2026-12-27](external-engine-baselines.md)), so do not read "never loses" beyond the empty board.

## Verdict for idea-pile #11

- **CONFIRMED:** the throughput/efficiency claim — equal fixed-baseline strength at ~½ the wall-clock,
  exact terminal values, ~half the plies.
- **SETTLED at this size (July said "refuted"): in the same time it does not train a stronger
  player than the control.** At equal epochs it trails by 5 to 11 points in 100; at equal time it is level at
  best (50% bare, 48% when both have the finisher; neighbours average 47%). One seed a side.
- **NOT killed:** the seek-VCT *objective* ("reach a VCT") is intact; the weak side is **defense**, as White.
  Untested fixes: keep recording moves past the terminus for the *losing* side (defense data);
  mix terminus + full games; a curriculum that lengthens the terminus over training. Natural next probe is
  **#101** — train the terminus player long: does p90 plies ever hit 81 (learns to *avoid* VCTs) or does it
  get "wicked strong at short games"?

## Long-run coda (#101): a stable attractor at p90 ≈ 14, never the 81 gate

> **RESULT (2026-07-01): HYPOTHESIS B HELD.** Trained LONG with **no evals**, the VCT-terminus player
> does **not** learn to avoid VCTs (p90 → 81, a full board = the old 9×9→11×11 graduation gate). Instead
> `selfplay/plies_p90` settles into a **rising-then-flattening fixed point at ≈14.5** (mean ≈9.6) — it gets
> *sharper at the same short game*, never longer ones. Every dial converges: a **stable attractor in the
> low teens**, ~6× short of 81.

> *(2026-12-26: the p90 curve below stands. Where the text leans on #100's "never learned to defend", read it
> as a guess: that evidence was two games per match.)*

**The run.** #101 asked the natural next question of #100: if you train the terminus player continuously
with `--internal-eval` **off** (just train, no train-time strength ladder), does `selfplay/plies_p90` ever
climb to **81** (the retired 9×9→11×11 gate = a full board)? Two hypotheses: **(A)** p90 climbs → the net
learns to *avoid* VCTs (emergent VCT-avoidance at equilibrium, both sides steering away from giving/taking
forced wins); **(B, Jason's bet)** it never gets there and just gets "wicked strong exploring short games."

A **fresh from-scratch** run (`vctsci-terminus` recipe verbatim — 64×4, `n_sim=100`, 4 workers,
`--vct-terminus --vct-terminus-budget 50`, `ema_tau=0.99`, 64 SGD-steps/epoch; the #100 terminus buffer
had died with its worktree, and fresh gives a clean single p90 timeline through the collapse phase). wandb
**`kgajrge4`** (`jasonyandell-forge42/gomoku`; run dir `~/data/vctsci-101-long/`, outside the repo, leaving
#100's preserved checkpoints untouched). At this writeup it had reached **~2,700 epochs (≈14× the #100 e500
slice) and was still riding its 12h / 1M-epoch wall** — but the trajectory had been flat at the fixed point
for ~1,000 epochs, so the scientific call (locked by ~e1,200) only hardened. Hand-off was to the #103
moonshot.

**The p90 trajectory (verified from `kgajrge4`, 200-epoch block means):**

| epoch block | p90 (block mean) | mean plies | loss/policy | loss/value |
|---|---|---|---|---|
| cold (e6–e21) | ~28 | ~19–21 | 4.38 | 0.39 |
| **200–399 (trough)** | **11.9** | 8.5 | 2.57 | 0.111 |
| 400–599 | 12.7 | 8.6 | 2.39 | 0.061 |
| 600–799 | 13.2 | 8.9 | 2.32 | 0.042 |
| 800–999 | 13.4 | 9.1 | 2.28 | 0.035 |
| 1000–1199 | 13.6 | 9.3 | 2.25 | 0.029 |
| 1200–1399 | 14.0 | 9.4 | 2.23 | 0.022 |
| 1600–1799 | 14.4 | 9.5 | 2.20 | 0.023 |
| 2000–2199 | 14.7 | 9.6 | 2.18 | 0.022 |
| 2400–2599 | 14.6 | 9.6 | 2.17 | 0.026 |
| 2600–2799\* | 14.6 | 9.6 | 2.17 | 0.030 |

\*partial (n=112). p90 **collapsed** from cold ~28 to the 11.9 trough by ~e85, then a **decelerating creep**
back up — increments off the trough of **+0.8, +0.5, +0.2, +0.2, +0.4, +0.2 …** flattening to **~14.5–14.6**
and holding there for the final ~1,000 epochs. **Never a hint of a climb toward 81.** mean plies pinned
~9 the whole way. Policy loss fell monotonically 4.38 → ~2.17 then flattened; value loss 0.39 → ~0.022,
flat. **Every dial converged to a fixed point** — the definition of a stable attractor, just a *rising* one
in the low teens.

**Mechanism — co-evolution, capped by the self-play ceiling.** The 11.9→14.5 creep is real but it is the
defender (its own EMA twin) learning to **postpone** the VCT by a few plies, *never to prevent* it — because
self-play offers no opponent strong enough to *punish* weak defense. The net got sharper at the **same ~9-ply
game** (pl/vl down), not at longer games. This is the #100 finding restated as a dynamical fact: the missing
half is DEFENSE, and self-play alone cannot supply it (the same self-play ceiling that #100 exposed
head-to-head). Hypothesis A (emergent VCT-avoidance) is **refuted**: avoidance would show as p90 marching
toward a full board; instead it asymptotes 6× short.

**Two confounds/caveats, stated honestly:**
- **`plies` is an unreliable defense proxy (the cap50-recall confound).** The terminus ends at the first
  *cap50*-detected VCT. As play sharpens, some genuine VCTs need **>50 nodes** and cap50 misses them, so
  **part** of the p90 creep is the detector **losing recall on the shifting distribution**, not the net
  genuinely defending longer. So the 11.9→14.5 rise over-states real defensive improvement — only
  a match against a real opponent can settle "did it learn defense". #100 seemed to have answered no
  (fires = 0); replayed from varied openings the finisher fires, so this is open.
- **"Gets stronger at short games" is INFERRED, not measured.** #101 ran with `--internal-eval` **off**, so
  there is **no** strength number for this run — the "sharper" claim rests entirely on falling `loss/policy`
  and `loss/value`, not on any fixed-baseline or H2H measurement. Read it as a plausibility argument, not a
  proof.

**Verdict.** Jason's bet (B) held: no VCT-avoidance, no march to 81 — a **stable attractor at p90 ≈ 14.5 /
mean ≈ 9.6**, the net sharpening inside the fast forced-win regime. This confirms the #100 diagnosis from a
second angle: the self-play defensive ceiling is *structural*, not a matter of undertraining — 2,700 epochs
of pure self-play buys a few plies of postponement and nothing more. **The way past the ceiling is
opponent-independent defensive signal** — a supervised VCT aux-head (#102) / the from-scratch VCT-gate +
aux-head gauntlet (#103), which regress the VCT structure directly rather than hoping a non-defending twin
will teach defense.

## Reproduce

- Cells: `scripts/run_sweep.py` → `vctsci-control` / `vctsci-terminus` (fresh 9×9; grow with
  `--resume <latest.pt> --epochs N --internal-eval`).
- Eval: `scripts/vctsci_finisher_eval.py --run <id> --out <jsonl>` (one matchup/process, EMA weights =
  `worker_weights.pt`), then `--collate <jsonl>`; `--list` shows the 21 matchups. Fan out with
  `seq 0 20 | xargs -P N ...` (wall-clock; MCTS is single-core-bound so a lone process leaves the GPU idle).
- Rapfi: `model:checkpoint=<champ>,vct_finish=50 vs external:cmd=run-rapfi,timeout_ms=50,size=9`
  (`GOMOKU_REPO=~/code/gomoku` so the wrapper finds `engines/rapfi/pbrain-rapfi`).
- Equal time: `scripts/vct_terminus_equal_time_9x9.sh` (`train`, then `match`; its header is the
  protocol). Training ran from a worktree at `0a39ed6`, the code of July's nets. Scores and training
  log: `evidence/gomoku_equal_time/` in the logbook repo. The net:
  `sweep_runs/vctsci-terminus-e1100/checkpoints/` (`epoch1100.pt`, and `worker_weights.pt`, its EMA).
- Checkpoints (worktree artifacts): `sweep_runs/vctsci-{terminus,control}/checkpoints/worker_weights.pt`
  (EMA @ e500).

## Cross-refs

- [idea-pile.md](idea-pile.md) #11 — the idea + this result's marker.
- [vct-cascade-run-2026-06-30.md](vct-cascade-run-2026-06-30.md) — the median-first-VCT-ply-19 finding that motivated it.
- [mega-vct-solver.md](mega-vct-solver.md) — the cap50 oracle (`solve_vct_mega_bb`) used as terminus + finisher.
- [launch-sequence-runbook.md](launch-sequence-runbook.md) — balanced-baseline / fast-attack-collapse indicators.
- `TRAINING_WIKI.md` 2026-06-30 (#100) + 2026-07-01 (#101) — the chronological run records.
- **#102 / #103** — the supervised VCT aux-head (and the from-scratch VCT-gate + aux-head gauntlet): the
  opponent-independent defensive gradient that the long-run coda argues is the way past this self-play ceiling.
