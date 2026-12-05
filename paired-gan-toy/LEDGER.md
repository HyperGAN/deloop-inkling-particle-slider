# Paired-GAN Toy — Campaign Ledger

**Lane founded:** 2026-12-04, Mikkel's direct brief (main chat).
**Home:** this directory (`paired-gan-toy/` in deloop-inkling-particle-slider).
**Cadence:** cron `paired-gan-toy-hillclimb`, 5×/day America/Denver, each
run advances the next sequential Phase-2 iteration(s) in this chat.
**House rules:** adversarial training only (MSE/KL/cosine = diagnostics,
never objectives; the oracle ceiling probe is the single labelled
exception and is ineligible); PRs target `develop` where the repo has
one (this repo has only `main`); no spend; Framework and the :8300 seat
untouched; compute on pop-os.

## Phase 1 — toy design + seeded leaderboard (2026-12-04) — DONE

Design decisions and why:

- **New toy, not the existing deloop toy.** The repo's existing toy
  (`experiments/toy-deloop`) trains by KL+MSE distillation, has no
  critic, no context, no memory channel, and no paired/pooled
  distinction — it cannot express the question. Built
  `paired-gan-toy/toy.py` instead, reusing the house slider geometry
  (128×4 bank, rank 8, alpha 8, zero-init up) and the looped-teacher
  shape (T=3 teacher vs T=1 student, band [2 blocks], coda after the
  slider so generator gradient flows through frozen network).
- **Harvested states.** Backbone frozen + adapter at the band exit ⇒
  n / y_t / m_t harvested once; training is exact, seconds per run,
  which is what makes 30 sequential iterations cheap.
- **Hard pair_id metric.** First cut used random rival teachers and
  saturated at 1.0 even for the no-adapter baseline. Replaced with
  neutral-nearest rivals (the 7 teacher responses whose neutral states
  are closest) — baseline 0.626, discriminative across all entries.
- **Anchored critic calibration (two failed forms, both measured):**
  1. BCE loss on the (bias − distance) score with a free 64→16
     projection + unbounded softplus scales: paired_mse 0.835
     (ratio 1.77, *worse than baseline*). Cause: distance scale race.
  2. Hinge loss, same free distance: 0.790 (ratio 1.67), improving to
     0.325 by step 100 then degrading — critic scale had already grown
     ~30×, and the 16-dim projection's 48-dim null space let the
     generator drift invisibly.
  3. **Adopted:** hinge loss + bounded full-rank learned distance
     (per-dimension scales in (0,2), fixed orthonormal projection,
     zero-init ⇒ starts as plain MSE). Anchored 0.2349, stable
     trajectory, grad alignment 0.753. This is a design calibration of
     the *incumbent*, recorded here, not a Phase-2 iteration.
- **Seeded results** (full table in LEADERBOARD.md): baseline 0.4723 ·
  direct 0.4404 (critic acc 0.992, alignment 0.379 — failure mode 1
  present as specified) · anchored 0.2349 · memory 0.2325 (memory
  channel: pass-2 prediction MSE 0.110 → 0.0126) · oracle floor 0.2240 ·
  swap paired 2.7088 at pooled 0.0000. All three required phenomena
  verified. Bar frozen: direct ≤ 0.2466 paired_mse and ≥ 0.769
  pair_id, 3-seed mean.
- **Determinism fix:** per-method seed used Python `hash()` (randomized
  per process); replaced with a byte-sum seed. Re-running `--all`
  reproduced the direct/anchored numbers exactly.

Phase 1 deliverables: `PROBLEM.md` (frozen), `LEADERBOARD.md` (seeded),
`toy.py`, `results/*.json`. Committed locally on branch
`paired-gan-toy`; **not pushed** (push/PR is Mikkel's call, listed in
the Phase-1 report to the main chat).

## Amendment (Mikkel, 2026-12-04 11:54 MT) — ParticleGAN-only, re-base

Mikkel amended the brief within the hour: **all training must run
through the real ParticleGAN** (production ConditionalParticleGAN,
EMPF recipe, PG 0.12.0 / core 0.15.3); literature/code sweep with
candidates landing as PRs; leaders marked explicitly and lead changes
reported; training budgets must reach convergence, with training
length recorded per entry.

Consequences, recorded honestly:

- **The Phase-1 seeded entries above were trained by a hand-rolled
  GAN loop (toy.py) and are INELIGIBLE under the amendment** —
  diagnostics only. Their qualitative findings (direct game stalls,
  anchored signal works, ceiling ≈ oracle floor) are hypotheses the
  re-seeded board must re-confirm through the core.
- **Re-base built as `toy_pgan.py`**, following the GLiDE product
  binding's shape: backend object with `.network` = adapter-only
  trainables, `.generated(prepared_row)`, frozen conditions tensor,
  critic (response, condition) → logits, `preset="empf"`,
  `optimizer_dense_profile="recipe"`, `response_domain=
  "continuous_vector"`, `penalty_input_domain="continuous"`,
  particles passed for the prior regularizer.
- **Toy v2 changes forced by the core contract** (PROBLEM.md
  amendment): rows = whole sequences (engine calls generated() per
  row; per-position rows cost ~0.85 s/step of Python overhead on CPU),
  condition = full per-position context flattened [1536], coda made
  position-local so sequence responses are exact. The core's game is
  residual-based: critic sees Gaussian noise (real) vs noise +
  (generated − target) (fake), conditioned on the row's context —
  formulations differ in critic design/conditioning, as the amendment
  prescribes.
- **Venue:** pop-os A6000, inkling-venv python (torch 2.14+cu130) +
  `PYTHONPATH=/tmp/pgan-libs` (core+PG pip-installed --target --no-deps
  from the pinned git commits: particle-sliders @f9418834 subdir
  packages/particle-sliders-core; ParticleGAN @v0.12.0 — neither is on
  PyPI). Local Train-0 venv (torch 2.9.1 CPU) also runs the core but
  at ~0.85 s/step for per-position rows it is the fallback only.
- Re-seed run: 3000 steps, batch 32 sequences, eval checkpoints at
  250/500/1000/2000/3000 steps double as the convergence check
  (amendment 4). Results land in `results-pgan/`; LEADERBOARD.md is
  rewritten around them with the leader named and training lengths
  recorded. The bar's absolute numbers move to the re-seeded anchored
  entry; its form does not change.
- **Re-seed results (2026-12-04, pop-os A6000, through the core):**
  baseline 0.4634 · **memory 0.2445 🏆 leader** (memory channel
  0.1101 → 0.0192) · anchored 0.2474 (plateaued by ~1000 steps;
  best checkpoint 0.2441) · **direct 1.1108 — DIVERGED** (ratio 2.40,
  pair_id 0.566 below the no-adapter baseline, critic loss ≈0.04–0.12
  the whole run: in the core's residual game the free MLP critic
  separates totally and the generator is pushed away from the target;
  the v1 hand-rolled direct game merely stalled — through the
  production engine the failure is sharper, and it is a training-
  dynamics/conditioning problem, not starvation: same 3000 steps,
  same recipe). Oracle floor re-measured on the v2 backbone: 0.2197.
  Swap 2.7233 at pooled 0. New bar: direct ≤ 0.2598 and pair_id
  ≥ 0.675 (3-seed mean).
- Literature sweep delegated (arXiv + GitHub) → `LITERATURE.md`;
  serious candidates land as PRs against this branch.

## Correction (Mikkel, 2026-12-04 11:56 MT) — EMPF is out; released base formulation

Mikkel superseded the EMPF wording: **do not use EMPF — use the
latest formulation, the released base formulation of ParticleGAN,**
as-is (hyperparameter tuning around it is allowed; substituting the
formulation is not).

Pinned target stack (verified by reading PyPI, the PG 0.16.0 wheel,
and the core source — 2026-12-04):
- **particlegan 0.16.0** (PyPI wheel, released 2026-12-03)
- **particle-sliders-core 0.16.0** (HyperGAN/particle-sliders; its
  engine pins PG_VERSION '0.16.0')
- **Base formulation: `unified_v17`** — particlegan 0.16.0's
  `DEFAULT_RECIPE` ("the selected Five-Laws capability-complete
  default"), which is also ConditionalParticleGAN's default preset
  in core 0.16.0 (optimizer_dense_profile 'recipe').

Consequences:
- **All EMPF numbers in this campaign (the re-seeded board and both
  candidate PRs) are superseded** and will be re-measured under
  unified_v17 before Phase 2 builds on them. They stay in the record
  labelled EMPF.
- The 5×/day cron is DISABLED until the re-base lands, so no EMPF
  iteration fires.
- **Install blocker (pending Mikkel's go):** particlegan 0.16.0 is a
  released PyPI wheel, but particle-sliders-core is not on PyPI —
  installing 0.16.0 means pip-installing from the
  HyperGAN/particle-sliders repo, and that source tripped an
  execution-risk check on this machine when cloned for inspection.
  The clone was deleted unprocessed beyond text greps; installing
  from it needs Mikkel's explicit go (asked 2026-12-04 via the main
  chat). No substitute formulation will be used in the meantime.

## Re-base onto unified_v17 (2026-12-04 evening; go from Mikkel 18:17 MT)

- Installed on pop-os into /tmp/pgan-libs16 (old env untouched):
  particlegan 0.16.0 (PyPI) + particle-sliders-core 0.16.0 (git,
  packages/particle-sliders-core); engine verified PG_VERSION 0.16.0,
  default preset unified_v17. toy_pgan.py preset switched EMPF →
  unified_v17; version pins recorded in every run JSON.
- Re-seeded board (3000 steps, seed 20261204, results-pgan16/):
  anchored **0.2362** (plateau ~250 steps), memory **0.2360** 🏆
  (nominal lead, dead tie; memory channel 0.0202 vs 0.1101 neutral),
  direct **0.5148** — under unified_v17 the direct game LEARNS first
  (0.3692 @500, beating baseline 0.4634) then degrades as D separates
  (d_loss 0.031 by 3000). The EMPF divergence verdict does not
  transfer; FM-1 stands, with a measurable early-learning window.
- Bar unchanged per the go: direct ≤ 0.2598 / pair_id ≥ 0.675
  (3-seed mean). Incumbents (0.236) now sit below the bar's number.
- Candidates re-measured under unified_v17 (3000 steps):
  **direct-local 0.3116** (pair_id 0.654; peak 0.2630 @250 — the best
  direct-game result under any formulation, now the standing best
  direct configuration) and direct-proj 0.6003 (rejected). Both
  still degrade as D separates, local slowest. PRs #2/#3 commented
  with the new numbers.
- Cron body updated to the unified_v17 pins; re-enabled once this
  re-base is committed. Phase 2 starts from this board.

## Candidate PRs (from LITERATURE.md — separate from Phase-2 iteration numbering)

Sweep delivered 2026-12-04: 10 candidates, all sources verified
(LITERATURE.md). Expressibility audit against the stock core is in
LITERATURE.md's addendum: the EMPF engine owns the loss and admits
only lr-ratio overrides, so loss-level candidates (GAN-CLS #2 —
the sweep's top pick — RpGAN #3, ContraGAN #4, AC-GAN #5,
feature-matching #6, hinge #7) are **not expressible without a new
reviewed ParticleGAN arm**; architecture-level ones are. Flagged to
Mikkel in the campaign report; campaign proceeds with the
expressible set.

- **PR #2 — projection discriminator (LITERATURE #1): REJECTED.**
  paired_mse 765.68 (trajectory 3.11/2.46/3.64/2.17/765.68),
  d_loss → 0.006, pair_id 0.112. Total separation, late blow-up.
- **PR #3 — PatchGAN-style local critic (LITERATURE #9): REJECTED.**
  paired_mse 54.58 (0.546 at step 250 — best early reading of any
  free critic — then 0.98/29.4/20.3/54.6), pair_id 0.265.

**Emerging characterization (measured, three architectures):**
through the core's residual game, every free-form critic tried
(concat MLP 1.11, projection 765.68, local 54.58) separates
completely and its gradient destroys the pairing, while the bounded
distance-form critic holds 0.245–0.247. Note what the re-base did to
the comparison: in the core, real/fake samples are noise vs
noise + (generated − target), so "anchored vs direct" collapses to
critic functional form over the same residual-space samples — the
teacher enters only through the core's own residual construction,
identically for all formulations. The binding constraint looks like
critic form (free vs bounded-metric) and training dynamics, not
conditioning style. That is the hypothesis space the Phase-2
iterations now work: lr-ratio (d_lr_mult), response_scale/sigma,
bounded-but-free hybrid critics, FiLM (#8, expressible).

Leader unchanged: memory-augmented anchored, 0.2445.

## Phase 2 — hill-climbing iterations (strictly sequential, ONE change each)

Standing best at campaign start: direct game, paired_mse 0.4404.
Target: ≤ 0.2466 with pair_id ≥ 0.769 (3-seed mean) — see PROBLEM.md.

Iteration log (hypothesis · change · result · verdict · next):

Standing best direct-game configuration at Phase-2 start (post re-base):
**direct-local, paired_mse 0.3116** (peak 0.2630 @250), pair_id 0.654.
Bar: paired_mse ≤ 0.2598 AND pair_id ≥ 0.675 (3-seed mean).

- **Iteration 1 — TTUR: slow the local critic (d_lr_mult 0.25).**
  Hypothesis: direct-local's early-peak-then-degrade signature is a
  critic-timescale problem — D separates (final d_loss 0.049, g_adv
  15.6) and its gradient then destroys the pairing; quartering the
  critic's lr (LITERATURE #10, expressible via recipe_overrides)
  should hold D in the informative regime and preserve the peak.
  Change (ONE): `direct-local-dlr025` = LocalCritic + unified_v17
  with `recipe_overrides={"d_lr_mult": 0.25}`; seed derivation pinned
  to the base method so the comparison is apples-to-apples. 3000
  steps, batch 32, seed 20261204, pop-os GPU 1 (GPU 0 busy with
  another lane — interleaved, not displaced). Result:
  **paired_mse 0.3051, pair_id 0.664, cosine 0.947, pooled 0.0193**
  (`results-pgan/iter01.json`, copy in `results-pgan16/`).
  Trajectory 0.2985 @250 → 0.2767 @500 → 0.2856 @1000 → 0.2808 @2000
  → 0.3051 @3000 vs base 0.2630 → 0.2705 → 0.2774 → 0.2811 → 0.3116:
  mid-training genuinely flatter (500–2000 band ±0.005 vs base's
  steady climb) and the endpoint edges the base on both metrics —
  but final d_loss 0.048 ≈ base's 0.049 (the critic still separates,
  just later), the 2000→3000 rise (+8.6%) means the run is
  budget-capped, not plateaued, and the 0.0065 margin is inside the
  run-to-run noise this board already flags for the 0.2360/0.2362 tie.
  **Verdict: REJECT as new standing best** — degradation delayed, not
  cured; timescale is a real but insufficient lever on its own.
  Next: Iteration 2 — dose-response on the same lever is possible
  (d_lr_mult 0.1), but the sharper test is the other named dynamics
  lever, response_scale/sigma, which changes the residual game's
  scale directly; alternatively a bounded-capacity local critic
  (architecture) so D *cannot* separate fully. Decide at iter-2 start
  from this entry: prefer the sigma lever, since d_loss still hit
  ~0.05 even at 0.25× lr — slowing arrival at separation did not
  change the destination.

**Marathon session (Mikkel's order 2026-12-04 20:37 MT): iterations
2–30 run back-to-back tonight**, in waves of single-change probes
against the standing best; per-iteration JSONs in `results-pgan/`
are the audit trail (wave-level git commits).

- **Iteration 2 — sigma 2.0 (soften the residual game by noise).**
  Hypothesis: doubling the engine's noise level sigma keeps the
  critic from separating and smooths its gradient. Change (ONE):
  `direct-local-sigma2` = LocalCritic + engine `sigma=2.0`. Result:
  **paired_mse 0.3642, pair_id 0.620, cosine 0.939, pooled 0.0192**
  (`results-pgan/iter02.json`, 3000 steps, wall 392 s). Trajectory
  0.3057 → 0.2960 @500 → 0.3624 → 0.3696 → 0.3642; final d_loss 0.17
  (vs base 0.049 — the critic indeed separated less) yet pairing got
  *worse* than the base local critic (0.3116). **Verdict: REJECT.**
  Less separation alone does not help; added noise degrades the
  gradient's information content. Next: the other scale lever,
  response_scale.
- **Iteration 3 — response_scale 2.0 (halve the residual gain).**
  Hypothesis: shrinking the residual the critic sees (fake = noise +
  (gen−target)/2) softens separation while keeping the noise fixed.
  Change (ONE): `direct-local-rs2` = engine `response_scale=2.0`.
  Result: **paired_mse 0.3445, pair_id 0.627, cosine 0.941, pooled
  0.0192** (`results-pgan/iter03.json`, wall 456 s). Trajectory
  0.3225 → 0.2944 @500 → 0.3338 → 0.3424 → 0.3445; d_loss 0.20.
  **Verdict: REJECT.** Same lesson as iter 2 from the other knob:
  both scale levers trade separation for signal quality and lose.
  The binding problem is the critic's gradient *direction*, not its
  saturation level. Next: complete the TTUR dose curve (iter 4),
  then attack critic form directly (SN, iter 5).
- **Iteration 4 — TTUR dose-response: d_lr_mult 0.1.**
  Hypothesis: iter 1 showed 0.25× delays separation; 0.1× may hold
  the critic in the informative regime for the whole run. Change
  (ONE): `direct-local-dlr01` = recipe_overrides d_lr_mult 0.1.
  Result: **paired_mse 0.2701, pair_id 0.665, cosine 0.953, pooled
  0.0175** (`results-pgan/iter04.json`, wall 468 s). Trajectory
  0.3133 → 0.3149 → 0.2971 → 0.2979 → **0.2701** — the first
  direct-game run whose trajectory *improves monotonically into the
  end of the budget* (degradation abolished, replaced by slow
  learning; run is budget-capped, not plateaued). **Verdict: ADOPT
  as standing best (superseded by iter 5 an hour later).** Final
  ≤ 0.28 triggers the 3-seed verification protocol — seeds
  20261205/06 queued with wave 2. Next: spectral norm (iter 5).
- **Iteration 5 — spectral-norm local critic (LITERATURE #7,
  expressible half).** Hypothesis: bounding the critic's Lipschitz
  constant architecturally (spectral norm on every linear) prevents
  the separating step-function outright, keeping a smooth, usable
  gradient field for the whole run. Change (ONE):
  `direct-local-sn` = LocalCriticSN. Result: **paired_mse 0.2573,
  pair_id 0.648, cosine 0.955, pooled 0.0205**
  (`results-pgan/iter05.json`, wall 484 s). Trajectory **0.2418 @250
  (best single checkpoint of any direct run)** → 0.2486 → 0.2481 →
  0.2501 → 0.2573 — essentially flat, and final d_loss 0.537: the
  critic *never separates*, exactly as theorized. Final paired_mse
  is below the bar's 0.2598 number on this seed; pair_id 0.648 is
  still under the 0.675 gate. **Verdict: ADOPT as standing best
  direct-game configuration.** 3-seed verification queued (peak and
  final both trigger the protocol). Next: wave 2 builds on SN —
  TTUR on SN, SN width, memory head on SN, rank on SN, sigma on SN,
  base lr on SN.
- **Iteration 6 — FiLM-conditioned local critic (LITERATURE #8).**
  Hypothesis: multiplicative per-layer conditioning makes the
  critic's gradient context-specific by construction. Change (ONE):
  `direct-local-film` = LocalCriticFiLM (zero-init FiLM heads).
  Result: **paired_mse 0.3102, pair_id 0.635, cosine 0.947, pooled
  0.0168** (`results-pgan/iter06.json`, wall 491 s). Trajectory
  0.3228 → 0.2987 → 0.3245 → 0.3286 → 0.3102; final d_loss 0.042 —
  the FiLM critic separates just like the plain one. **Verdict:
  REJECT.** Conditioning style is not the binding lever (consistent
  with the re-base note: in the core's residual game, formulations
  differ mainly in critic functional form and dynamics). Next:
  wave 2 on the SN standing best.

## 3-seed verifications (wave 1 configs)

- **direct-local-dlr01 (iter 4):** seeds 20261204/05/06 paired
  0.2701 / 0.2894 / 0.2902 → **mean 0.2832**; pair_id 0.665 / 0.689 /
  0.663 → **mean 0.672**. Bar NOT met (needs ≤ 0.2598 / ≥ 0.675).
- **direct-local-sn (iter 5):** paired 0.2573 / 0.2575 / 0.2660 →
  **mean 0.2603**; pair_id 0.648 / 0.714 / 0.661 → **mean 0.674**.
  Bar NOT met — misses paired by 0.0005 and pair_id by 0.001. The
  SN family is verified *at* the bar, not over it.

## Wave 2 — iterations 7–12 (vs standing best direct-local-sn)

- **Iteration 7 — SN + d_lr_mult 0.25.** Hypothesis: a slower SN
  critic might refine further. Result: **paired_mse 0.2699,
  pair_id 0.667, cosine 0.953, pooled 0.0214**
  (`results-pgan/iter07.json`, wall 486 s); trajectory 0.2712 →
  0.2622 → 0.2609 → 0.2574 @2000 → 0.2699. **Verdict: REJECT** —
  TTUR does not stack on SN; spectral norm already sets the
  critic's effective timescale.
- **Iteration 8 — SN critic width 256.** Hypothesis: more critic
  capacity within the Lipschitz bound = finer residual features.
  Result: **paired_mse 0.2506, pair_id 0.666, cosine 0.957, pooled
  0.0206** (`results-pgan/iter08.json`, wall 514 s). **Verdict:
  ADOPT (briefly) as standing best.** (Verification deferred —
  superseded by iters 10–11 before its seeds ran; noted honestly.)
- **Iteration 9 — SN + memory-prediction head (direct).** The
  student predicts pass-2 memory and mixes it into the slider
  control; critic stays the plain SN local critic on the response —
  no teacher state anywhere near the critic. Result: **paired_mse
  0.2544, pair_id 0.664, cosine 0.956, pooled 0.0187**
  (`results-pgan/iter09.json`, wall 460 s). **Verdict: REJECT** as
  standing best (beats SN-128's 0.2573, loses to SN-w256) — but a
  positive signal: generator-side memory prediction helps a direct
  game too, without any anchored memory channel.
- **Iteration 10 — SN + slider rank 16 (adapter capacity).**
  Hypothesis: the rank-8 column space holds only 55% of the
  teacher band-delta energy (analytic ceiling); rank 16 widens the
  reachable set. Result: **paired_mse 0.2462, pair_id 0.660,
  cosine 0.957, pooled 0.0181** (`results-pgan/iter10.json`, wall
  376 s). **Verdict: ADOPT (briefly) as standing best.** FM-2
  (reachability) measurably binds: capacity alone bought −0.011
  under an identical critic.
- **Iteration 11 — SN + sigma 0.5 (sharpen the residual game).**
  Hypothesis: with the critic Lipschitz-bounded, halving the noise
  sharpens the residual signal D adjudicates — the reverse of
  iters 2–3, where a free critic exploited softness by separating.
  (First attempt at this run was lost to a runtime restart that
  killed the training process before it wrote output; re-run from
  scratch, same config and seed.) Result: **paired_mse 0.2332,
  pair_id 0.676, cosine 0.960, pooled 0.0198**
  (`results-pgan/iter11.json`, wall 711 s). Trajectory flat
  0.2344 → 0.2359 → 0.2379 → 0.2392 → 0.2332; d_loss 0.478.
  **Single-seed, this clears BOTH bar numbers (≤ 0.2598, ≥ 0.675)
  and edges the overall leader (memory anchored, 0.2360).**
  **Verdict: ADOPT as standing best direct-game configuration.**
  3-seed verification queued immediately (seeds 20261205/06) —
  leader/breakthrough claims wait on it.
- **Iteration 12 — SN + base lr halved (0.014 → 0.007).** Result:
  **paired_mse 0.2531, pair_id 0.661, cosine 0.956, pooled 0.0215**
  (`results-pgan/iter12.json`, wall 414 s). **Verdict: REJECT** —
  better than plain SN, worse than every wave-2 winner; the recipe's
  lr is not the constraint. Next: wave 3 on sn-sigma05 (sigma dose
  0.25 / 0.75, +rank16, +w256, +mem, +response_scale 0.5), plus
  verifications for sn-sigma05 and sn-rank16.

## 🎯 BREAKTHROUGH — bar met, 3-seed verified (2026-12-04, marathon)

**direct-local-sn-sigma05** (iter 11's configuration: per-position
local critic with spectral norm on every linear, engine sigma 0.5,
stock slider rank 8, unified_v17 as-is) verified on the full
protocol — seeds 20261204 / 20261205 / 20261206, 3000 steps each:

| seed | paired_mse | pair_id | cosine | pooled |
|---|---|---|---|---|
| 20261204 | 0.2332 | 0.676 | 0.960 | 0.0198 |
| 20261205 | 0.2389 | 0.739 | 0.960 | 0.0208 |
| 20261206 | 0.2421 | 0.677 | 0.959 | 0.0208 |
| **mean** | **0.2381** | **0.697** | 0.960 | 0.0205 |

Bar: paired_mse ≤ 0.2598 ✓ (margin −0.022) AND pair_id ≥ 0.675 ✓
(margin +0.022). No teacher state enters the critic (it sees only
the core's residual samples + the frozen context); no regression
term anywhere in training; the run JSONs are
`results-pgan/iter11.json`, `iter11v-20261205.json`,
`iter11w-20261206.json`.

**The campaign's question is answered: the direct game CAN match
the anchored critic on the paired metric** — on this toy, through
the production ParticleGAN core — once (a) the critic is local
(per-position) so every wrong position keeps a live gradient,
(b) the critic is Lipschitz-bounded (spectral norm) so it cannot
separate into a step function (final d_loss ≈ 0.48–0.55 across all
SN runs vs 0.02–0.05 for free critics), and (c) the residual game
is sharpened (sigma 0.5) so the bounded critic adjudicates a
higher-SNR signal. On the campaign seed the direct entry (0.2332)
also edges both incumbents (memory 0.2360, anchored 0.2362); the
3-seed mean (0.2381) is statistically level with them — the claim
is *parity without the anchor*, which is exactly what the bar
asked for.

**Stop condition triggered:** per the campaign rules the marathon
stops here. Iterations 13–30 were NOT run; the wave-3 probes and
the sn-rank16 verification seeds were queued behind the sigma05
verification and were cancelled when it landed (one in-flight
rank16 verification run was stopped). The 5×/day cron's own stop
condition (bar met + verified → report + disable) now applies —
flagged for the main chat in the iteration-30-style report.

What the 12 iterations measured, in one paragraph: the direct
game's failure was never conditioning style (FiLM ≈ concat,
iter 6), never saturation level per se (softening via sigma/rs
made it worse, iters 2–3), and only partly timescale (TTUR dose
0.25 → 0.1 flattened then fixed the trajectory, iters 1/4, verified
0.2832 — real but insufficient). It was critic *form*: an
unbounded free critic separates and its gradient then points
nowhere useful (FM-1); bounding its Lipschitz constant converts
the same game into a smooth, persistent teaching signal, and
adapter capacity (rank 8 → 16, iter 10: −0.011) is the second,
smaller term (FM-2). Sharpest next hypothesis, if the campaign
ever reopens: sn-sigma05 + rank 16 (the two best single changes
were never combined) and a sigma dose scan 0.25/0.75 around the
winner — both were queued as iters 13–14/17 and are the obvious
first probes.

## Flexible-Lipschitz round (Mikkel's direction, 2026-12-04 23:19 MT)

Mikkel's critique of the breakthrough: "adding spectral norm is a
bit underwhelming as a response. the Lipschitz should be able to be
flexible with our formulation." The SN win stands as the control to
beat (direct-local-sn-sigma05, 3-seed 0.2381 / 0.697). This round
races formulation-native, FLEXIBLE Lipschitz control of D. An arm
takes the board only by beating 0.2381 on the 3-seed mean with
pair_id >= 0.675. Every arm reports its d_loss trajectory, not just
the final number — the mechanism is the deliverable.

Expressibility audit (engine source, core 0.16.0, read before
implementing):
- recipe_overrides whitelist is {num_particles, z_dim, batch_size,
  total_steps, lr, d_lr_mult, prior_lr_mult, training_precision};
  the critic penalty is recipe-fixed (make_critic_penalty) and the
  engine's own comment reads "Alternative objectives/optimizer laws
  require a separately reviewed arm."
- **Arm 4 (GP-style / b_cap-spirit gradient penalty): NOT
  EXPRESSIBLE through the stock engine — STOPPED, not forked.**
  Caller owns no loss or penalty surface. (unified_v17 carries its
  own built-in penalty, d_pen ~0.001-0.02 in our runs, but its form
  and weight are recipe-fixed.) Reviving this arm = the parked
  reviewed-core-arm decision, Mikkel's separate call.
- **Arm 2 penalty form** (a loss term holding d_loss in a band):
  likewise not expressible — implemented in its architectural form
  (softband, below) and labelled as such.
- Arm 3 is expressible exactly: sigma is a plain engine attribute
  read per batch (engine.py: self.sigma, used in _batch), and the
  harness owns the step loop — a caller-side band controller on
  measured d_loss adjusts it between steps. No core change.

Arms (all vs the winner's configuration; arms 1-2 inherit sigma 0.5
so the ONE change is the Lipschitz mechanism):
- **F1 snscale** (`direct-local-snscale`): SN linears with a
  learnable per-layer gain exp(log_g), log_g init 0 — the Lipschitz
  budget is trained by the game.
- **F2 softband** (`direct-local-softband`): free local critic,
  per-position logits through a learnable soft clamp
  g*tanh(raw/g), g = softplus trained (init ~5) — D's confidence
  band is chosen by the game, softly.
- **F3 adapsigma** (`direct-local-adapsigma`): winner's SN critic;
  sigma starts at stock 1.0 and a band controller (window 50 steps,
  band [0.40, 0.60] on mean d_loss, x0.87 / x1.15, clamp
  [0.25, 2.0]) steers it — formulation-native adaptive coupling.
- Secondary (queued behind the headline arms): sn-sigma025,
  sn-sigma075, sn-sigma05-rank16 (wave-3 paths, already in the toy).

### Round execution — PG 0.16.0-era (2026-12-04 ~23:30 MT)

All six arms run on the 0.16.0 env (/tmp/pgan-libs16) for internal
consistency with the 0.2381 control; entries marked PG 0.16.0-era.

**Mechanism hypotheses — written BEFORE any result was harvested
(pre-registered reads; the batch was launched but no JSON had been
opened when these were written):**

Control recap (measured): the SN winner's d_loss settles ≈0.48
(iter05 SN: 0.537); every unbounded critic in the campaign collapsed
to d_loss 0.02–0.05 and pairing died with it.

- **F1 snscale.** The game should spend its freedom asymmetrically:
  early-layer gains grow (>1 — more sensitivity where response meets
  context) while the output-layer gain shrinks (<1 — bounded logit
  scale), i.e. the critic reallocates a roughly fixed Lipschitz
  budget rather than inflating it. Signature if true: d_loss settles
  in the SN band (~0.45–0.60) and the score lands ≈ the winner. If
  instead all gains grow together, d_loss collapses toward
  separation and the score degrades — that rules OUT naive learnable
  scaling (the game spends freedom on separation, FM-1 verbatim).
  If all gains shrink, the critic bought safety at the price of
  signal. Prediction: a split, score within ±0.01 of the winner, no
  clear beat.
- **F2 softband.** The clamp bounds logit magnitude, NOT the critic's
  slope in input space — the one quantity SN actually controls. A
  free body can still separate by driving raw logits out (tanh
  saturates, per-position scores pin at ±g, and G's gradient through
  the saturated tanh dies). Two failure signatures: g learned DOWN
  → scores pin early, pairing stalls after ~500 steps while d_loss
  sits deceptively mid-band; g learned UP → softband degenerates to
  the free critic and d_loss collapses to ~0.05. Prediction: does
  not reproduce SN's steady teaching; final score worse than the
  winner. The learned g's direction is the discriminating evidence.
- **F3 adapsigma.** The controller holds d_loss in [0.40, 0.60] by
  construction, so its score is the experiment: at sigma 1.0 the SN
  critic already ends in-band (iter05: 0.537), yet sigma 0.5 bought
  0.2573 → 0.2332. If adapsigma (predicted: sigma drifts only
  mildly, ~1.0–1.3, d_loss in band) lands ≈0.25–0.26, that rules
  OUT d_loss band *position* as the active ingredient and rules IN
  the noise level itself (gradient smoothing / SNR). If it matches
  0.2332, band position was the mechanism after all. Either result
  is sharp.
- **sn-sigma025 / sn-sigma075 (dose scan).** If sigma's benefit is a
  smooth gradient-SNR effect with an interior optimum near 0.5, both
  bracket it at ~0.24–0.26 and their asymmetry says which side of
  the optimum 0.5 sits on. A monotone dose response instead would
  say 0.5 was not an optimum at all.
- **sn-sigma05-rank16.** The two best single changes (iter10 rank
  16: −0.011 on the SN base; iter11 sigma 0.5) were never combined.
  If the levers act on different bottlenecks (FM-1 critic-side,
  FM-2 reachability) they stack sub-additively → ~0.222–0.228, the
  round's most likely board-taker. If it does NOT beat 0.2332, the
  levers share one bottleneck at this scale.

(Post-run reads are appended per arm below, against these.)

### Named arm (Mikkel, 2026-12-04 23:24 MT): relativistic paired critic — STOPPED at the expressibility gate

Mikkel's specified form: **D([G(neutral), neutral], [target,
neutral])** — one evaluation taking BOTH pairs, judging whether the
generated sample stands in the same relation to the shared neutral
as the target does. No residual, no diff term; target enters only
as the real sample. (Production reference: Anima's critic is
relativistic-paired but over the normalised residual; this form
keeps the pairing, drops the residual.)

**Verdict: NOT expressible through the stock engine — arm stopped,
not forked** (per Mikkel's own rule for this round). Evidence from
core 0.16.0 engine source: the loss is computed from separate unary
evaluations — `d_loss(critic(d_real, cond), critic(d_fake, cond))`
(engine.py:560, likewise g_loss :574) — and the reference law is
fixed Gaussian noise (engine.py:308): the "real" branch is noise,
the fake is noise + (generated - target)/scale. The critic never
sees the target, never sees two samples jointly, and the loss is
non-relativistic. Hosting Mikkel's form needs a pairwise
relativistic host — an engine change, i.e. the separately reviewed
core arm that has been parked as his decision since the literature
sweep. This specification is now the concrete payload for that
decision (flagged to Mikkel 2026-12-04 23:2x MT).

Considered and rejected as a substitute: putting [target, neutral]
in the direct critic's condition. It is not relativistic (still
unary evaluations, real branch still noise), and it routes teacher
state into the direct critic — the leakage the campaign's direct
game is defined against. Not implemented without his say-so.

## Round 2 — pairwise formulation (Mikkel's go, 2026-12-04 23:27 MT)

"great go ahead. lets do another 30 tests. parallelize as much as
the box will hold. lets figure out these pairwise sliders
formulation"

- **The reviewed core arm is APPROVED and BUILT:** a relativistic
  paired host, additive and separable in toy_pgan.py (section
  "REVIEWED CORE ARM — relativistic paired host"). It implements
  Mikkel's form exactly: critic scores a (sample, neutral) pair;
  loss is relativistic over the two pairs of the same row (paired
  RpGAN): d = BCE(s_real - s_fake -> 1) + BCE(s_fake - s_real ->
  0), g mirrored. No residual, no diff term, no noise reference
  law; target appears only as the real sample. Spec'd from Anima's
  relativistic-paired production critic minus the normalised
  residual. Host optimizer law is its own (Adam, lr 0.012 mirroring
  the recipe headline rate, betas (0.0, 0.999)) and is documented
  as such — the stock engine and unified_v17 remain the reference
  for all other arms; board claims from the host are labelled
  engine=RelativisticPairedHost.
- Round shape: 30 tests, parallel batches on pop-os (8 workers,
  4 per GPU, ~0.9 GB each). Headline: the pairwise host raced
  against both leaders (anchored-with-diff 0.2360; pointwise direct
  winner 0.2381) and composed with the flexible-Lipschitz arms.
  Board discipline unchanged: a claim needs the 3-seed mean
  (paired_mse vs 0.2381, pair_id >= 0.675); d_loss / score-gap
  trajectories reported per arm.
- Pair methods implemented + smoke-tested: pair-local,
  pair-local-sn, pair-local-snscale, pair-local-softband,
  pair-global, pair-local-ragan (batch-mean relativistic),
  dynamics: -sn-lr006, -sn-lr024, -sn-dlr05, -sn-dsteps2,
  -sn-noise01, -sn-mem (pairs over [y, m] vs [y_t, m_t]).

### Round-2 research addendum (Mikkel: "do research and really dig deep on each cycle", 2026-12-04 23:31 MT)

Per-cycle discipline, effective immediately for both running
rounds: every test carries (1) a mechanism-level hypothesis BEFORE
the run — what it should do to the d_loss / score-gap trajectory
and why, grounded in a named source or a prior measured result in
this ledger; (2) a post-run analysis that reads the trajectory
against the prediction and states what the result rules in or out.
A number without its mechanism read does not count as a dug cycle.

Research grounding for the pairwise round (swept 2026-12-04):
- **RpGAN is a proper divergence** (Jolicoeur-Martineau, "On
  Relativistic f-Divergences", arXiv:1901.02474; original
  arXiv:1807.00734 = LITERATURE #3). Why the paired form might
  teach where pointwise saturates: D's output is a COMPARISON, so
  as G improves the task stays informative — the score gap, not an
  absolute confidence, carries the gradient. Prediction for wave 1:
  if the form teaches, the score gap should close smoothly toward
  ~0 while paired_mse falls, WITHOUT the pointwise pattern
  (d_loss -> 0.03 separation, then G degrades). If the gap slams
  shut early while paired_mse stalls, the critic is winning on a
  shortcut feature of the pair (watch pair_id for which).
- **Our pairing is stronger than the paper's**: RpGAN pairs real
  and fake at random; the host pairs by ROW (same neutral) — the
  comparison is conditional, which is exactly the paired metric's
  structure. The divergence argument carries; the row-pairing is
  the campaign's own contribution to test.
- **R3GAN** ("The GAN is dead; long live the GAN!", arXiv:
  2501.05441): the modern principled baseline is RpGAN + 
  zero-centered R1+R2 gradient penalties, with local convergence
  guarantees — regularization, not architecture tricks, is what
  stabilizes the relativistic game. Our host v1 ships WITHOUT a
  penalty; R3GAN predicts it may separate or oscillate. New arms
  implemented in response: pair-local-r1r2 / pair-local-sn-r1r2
  (lambda 0.5, host-side — the penalty the stock engine forbids is
  expressible in the host because the host owns its loss).
- **The paired form is a contrastive critic**: (target, neutral)
  is the positive pair, (G(neutral), neutral) the negative pair,
  neutral the shared anchor — the binary form of the
  ContraGAN/InfoNCE family (LITERATURE #4; InfoMax-GAN,
  arXiv:2007.04589, shows contrastive discriminators stabilize
  conditional GANs). Consequence: mismatched-pair negatives
  (GAN-CLS, LITERATURE #2 — parked for the stock engine) are
  native here. New arms: pair-local-con / pair-local-sn-con —
  the real pair must also beat a mismatched real pair (another
  row's target against the same neutral), weight 0.5. Prediction:
  if pairing information is what the critic lacks, -con arms lift
  pair_id specifically, not just paired_mse.

## Round 2 — test log (30 tests, parallel on pop-os)

Era note: wave 1 runs on /tmp/pgan-libs16 = **PG 0.16.0 era**
(toy copy at 1f6dacf, versions recorded per-JSON). Per the 23:28 MT
addendum, all runs switch to /tmp/pgan-libs162-fixed (PG 0.16.2)
when it lands; the switch point will be marked here. Bars are
era-independent: 0.2360 (anchored) / 0.2381 (direct winner).

### Wave 1 — pairwise headline (6 tests, seed 20261204, PG 0.16.0 era)

Hypotheses written after launch but BEFORE any wave-1 result was
read (runner started 23:29 MT; no JSON harvested at writing).

- **T1 pair-local** (free per-position pair critic, paired RpGAN,
  no penalty). R3GAN (arXiv:2501.05441) predicts a penalty-free
  relativistic game may separate or oscillate; the addendum's
  RpGAN read predicts the opposite failure shape vs pointwise:
  because D's output is a comparison, the score gap should close
  smoothly toward ~0 while paired_mse falls, WITHOUT the pointwise
  pattern (d_loss -> 0.03, then G degrades; cf. direct-local
  0.3116, peak-then-degrade). Prediction: relativistic d_loss
  stays in a mid band, gap narrows gradually, paired_mse beats
  0.3116. Failure signature to watch: gap slams shut early +
  paired_mse stalls + pair_id flat = shortcut feature in the pair.
- **T2 pair-local-sn**. Phase 2's binding lever was critic
  Lipschitz (SN: 0.3116 -> 0.2573 pointwise). Prediction: the
  smoothest gap closure of wave 1 and best-or-near-best
  paired_mse; but its margin over T1 should be SMALLER than in
  Phase 2 if SN's win was specifically about pointwise saturation
  (the relativistic loss already resists saturation).
- **T3 pair-local-snscale** (learnable per-layer SN gain; the
  flexible-Lipschitz mechanism composed into the pair host).
  Prediction: >= T2 if the game wants a larger Lipschitz budget
  than fixed SN allows; log_g drift direction is itself the read.
- **T4 pair-local-softband** (learnable soft clamp on logits).
  In the relativistic form the logit DIFFERENCE carries the
  signal, so bounding individual logit confidence should matter
  less than in the pointwise flex round. Prediction: mid-pack;
  gap bounded, paired_mse between T1 and T2.
- **T5 pair-global** (one score per whole-sequence pair).
  Coarser credit assignment than per-position. Prediction:
  stabler gap but worse paired_mse and pair_id than pair-local —
  pairing resolution is the local critic's edge (Phase 2: local
  beat global-style concat critics throughout).
- **T6 pair-local-ragan** (batch-mean relativistic, RaGAN).
  Comparison against batch means smooths the signal but dilutes
  per-row pairing pressure. Prediction: stable training, pair_id
  specifically LOWER than the row-paired arms — this tests
  whether row-pairing (the campaign's contribution beyond the
  paper) is doing measurable work.

### Night extension (Mikkel, 2026-12-04 23:34 MT)

"actually keep going in parallel with the actual gan formulation
all night until 8am." The 30-test cap is lifted; the round runs
parallel batches until 08:00 MT 2026-12-05 with the relativistic
paired host as the headline. Axes pre-built for the night
(smoke-tested): loss shape (pair-local-hinge, pair-local-sn-hinge),
the neutral's role (pair-local-band / pair-local-sn-band — pair
element is the band state n instead of the neutral response y_n;
pair-zero — ablation control: neutral zeroed, does D use it at
all?), mismatched-neutral negatives (pair-local-xneut — the fake
pair with a WRONG neutral must score below the real pair).
Controls stay the pointwise winner + anchored leader; era rules
and 3-seed board discipline unchanged. Night report due to the
main chat at 08:00 MT.

### Mandate extension (Mikkel, 2026-12-04 23:34 MT)

30-test cap LIFTED: parallel waves (8 workers) run until 08:00 MT
2026-12-05, headline = the paired host all night (pointwise /
anchored = controls only). New axes at HEAD d89b501: hinge loss,
neutral-source (band / zero ablation), mismatched-neutral
negatives. Dig-deep discipline unchanged.

### Wave 2 — gating axes (8 tests, seed 20261204; hypotheses pre-registered before launch AND before wave-1 results were read)

- **T7 pair-zero (ABLATION: neutral zeroed in both pairs).**
  Foundational: does D use the neutral at all? If the neutral
  carries the pairing, zeroing it degrades the game toward a
  marginal comparison: prediction — pair_id falls hard toward the
  no-pairing regime and paired_mse worsens materially vs
  pair-local (T1). If pair-zero ~= pair-local, the neutral is
  decorative, D is judging samples not relations, and EVERY pair
  result this round must be reinterpreted before further spend.
- **T8 pair-local-band** (pair's neutral element = band state n,
  not the response y_n). The teacher's loop lives in band space;
  the relation may be easier to judge there. Prediction:
  paired_mse <= T1, pair_id up. (Neutral is the frozen student's
  own band state, identical across both pairs — not teacher
  state, no leakage.)
- **T9 pair-local-sn-band.** Composition of T8 with SN. If both
  levers bind, this is wave 2's best; if band's gain vanishes
  under SN, the two were fixing the same signal problem.
- **T10 pair-local-hinge** (relativistic hinge). Loss-shape axis:
  hinge gives linear gradients outside the margin and zero inside
  — prediction: gap settles near the margin instead of closing to
  ~0, late-training trajectory flatter than BCE (T1), paired_mse
  comparable; rules loss shape in/out as a binding axis.
- **T11 pair-local-sn-hinge.** Does hinge add anything on top of
  SN? Prediction: ~T2 unless the mechanisms bind different
  failures (saturation vs separation).
- **T12 pair-local-xneut** (mismatched-neutral negatives: real
  pair must also beat target against another row's neutral).
  The ablation's complement — forces D to condition ON the
  neutral. Prediction: if D under-uses the neutral (watch T7),
  xneut lifts pair_id SPECIFICALLY (the -con prediction shape,
  applied to the neutral slot instead of the target slot).
- **T13 pair-local-r1r2** (R3GAN prescription: RpGAN +
  zero-centered R1+R2, lambda 0.5, host-side). R3GAN's claim is
  regularization, not architecture, stabilizes the relativistic
  game. Prediction: smoothest non-oscillating gap closure of the
  free-critic arms; if T1 separates/oscillates and T13 does not,
  the penalty — expressible only because the host owns its loss —
  is the mechanism, and SN's Phase-2 win gets a rival explanation.
- **T14 pair-local-sn-r1r2.** Penalty on top of SN. Prediction:
  ~T2 if SN already supplies the stability; better only if R1+R2
  binds a different failure than the Lipschitz bound.

### Wave 1 — RESULTS (PG 0.16.0 era, seed 20261204, host runs ~17-32 s each)

| test | method | paired_mse | pair_id | cos | pooled | d_loss | score_gap |
|---|---|---|---|---|---|---|---|
| T1 | pair-local | 16.5883 | 0.298 | 0.450 | 8.7614 | 0.000 | 17.53 |
| T2 | pair-local-sn | 0.6479 | 0.523 | 0.901 | 0.0431 | 0.483 | 1.477 |
| T3 | pair-local-snscale | 5.2476 | 0.430 | 0.653 | 2.0421 | 0.000 | 14.25 |
| T4 | pair-local-softband | 1.0218 | 0.501 | 0.835 | 0.1700 | 0.0002 | 9.56 |
| T5 | pair-global | 10.1943 | 0.415 | 0.644 | 4.6696 | 0.000 | 276.6 |
| T6 | pair-local-ragan | 10.7960 | 0.367 | 0.469 | 4.8538 | 0.000 | 19.60 |

**Analysis vs the pre-registered predictions — the headline
prediction was WRONG, informatively.** The relativistic form did
NOT resist separation: with a free critic it separates faster and
harder than the pointwise game ever did (T1: d_loss exactly 0,
gap 17.5, paired_mse 0.83 @250 -> 16.59 @3000; T5/T6 the same at
gap 277 / 19.6). Only SN (T2) kept the game alive at all — and
even it degrades slowly (0.527 -> 0.648, WORSE than the 0.4634
baseline) with a healthy-looking mid-band d_loss 0.483 and an
unclosed gap of 1.477.

**Mechanism (the shortcut, identified):** at init the slider is
zero-init, so candidate == neutral exactly, while target =
neutral + teacher delta. The pair task is therefore trivially
separable from step 0 on ONE feature: **distance from neutral**
(real pair's sample sits a full teacher-delta away from the
neutral; fake pair's sample sits ON it). D learns "far from
neutral = real"; G's gradient then pushes the candidate AWAY
from neutral in whatever direction increases D's score — not
toward the target — and paired_mse explodes. This is the
addendum's shortcut signature in mirror image: the gap slams
OPEN (not shut) while pairing stalls/collapses. It also explains
T3 (snscale): the learnable gain is trained by D's loss, D wants
capacity, the gain escapes the bound -> separation. And T4: a
soft clamp bounds each logit but the DIFFERENCE of two clamped
logits still saturates once g grows. T2's SN bounds the slope of
the distance feature, so G is not flung out — but the surviving
signal still points "away" more than "toward", hence slow
degradation under a healthy-looking d_loss. **d_loss health is
not sufficient evidence of teaching in the paired form; the gap
direction is the tell.**

Ruled in/out: (i) row-pairing alone does not fix FM-1 — the
paired game's initial condition CONTAINS a shortcut the
pointwise noise-residual game does not (there the real branch is
noise and the fake is noise+residual, symmetric around 0 — no
free magnitude feature). (ii) RaGAN's batch-mean comparison does
not dilute the shortcut (same feature, batch version). (iii) The
anchored critic's success is now explained from the other side:
comparing candidate to TARGET (learned distance y - t) denies D
the distance-from-neutral feature entirely.

Wave 2 (already launched: zero/band/hinge/xneut/r1r2 arms) is
exactly the right probe set for this diagnosis: pair-zero tests
whether the neutral matters at all under the shortcut; xneut
(target vs wrong neutral) is a comparison the magnitude feature
CANNOT win, so it isolates relational signal; r1r2 tests whether
penalty pressure blunts the shortcut's slope like SN did, but
without bounding capacity.

### Wave 2 — RESULTS (PG 0.16.0 era, seed 20261204)

| test | method | paired_mse | pair_id | cos | pooled | d_loss | score_gap |
|---|---|---|---|---|---|---|---|
| T7 | pair-zero (ablation) | 1.8761 | 0.431 | 0.772 | 1.2710 | 0.000 | 73.2 |
| T8 | pair-local-band | 5.7809 | 0.403 | 0.597 | 1.8599 | 0.000 | 16.6 |
| T9 | pair-local-sn-band | 1.7503 | 0.559 | 0.910 | 0.2138 | 0.432 | 1.565 |
| T10 | pair-local-hinge | 0.4634 | 0.581 | 0.922 | 0.1945 | 2.000 | 0.013 |
| T11 | pair-local-sn-hinge | 0.4634 | 0.581 | 0.922 | 0.1945 | 2.000 | 0.015 |
| T12 | pair-local-xneut | 1.8835 | 0.449 | 0.765 | 0.4937 | 0.000 | 170.9 |
| T13 | pair-local-r1r2 | 0.4690 | 0.594 | 0.920 | 0.0296 | 0.135 | 3.799 |
| T14 | pair-local-sn-r1r2 | 0.4268 | 0.583 | 0.927 | 0.0244 | 0.463 | 1.466 |

**Analysis vs predictions:**
- **T7 pair-zero diverged (gap 73)** — with the neutral zeroed, D
  separates just as totally. The neutral is NOT the separation
  feature; the sample-side magnitude feature is available with
  any (or no) neutral. The ablation gates interpretation as
  designed: nothing in waves 1-2 shows D using the RELATION; all
  separations are consistent with distance-from-neutral (or
  -origin). Pairing pressure has not yet been isolated in any
  arm — the -con arms (wave 3) are the first designed to force it.
- **T8/T9 band neutral: no rescue.** Free critic diverges (T8);
  SN-band (T9) tracks SN-response early (0.556 @250) then blows
  up late (0.80 @2000 -> 1.75 @3000) despite d_loss 0.43 — late
  G-side destabilization, worse than T2. Band space does not
  defuse the shortcut. Neutral-source axis: closed (response
  neutral >= band neutral; zero proves the slot is not the lever).
- **T10/T11 hinge: DEAD, and the code says why (read, not a
  bug).** rel_terms hinge is per-sample and standard:
  relu(1-d)+relu(1+d) for both losses. For |d|<1 both terms are
  active and their gradients cancel EXACTLY — the loss is flat
  inside the margin. At init both pairs pass through the same
  fresh critic, so per-sample gaps start ~0.01 (measured end
  gap 0.013), deep inside the dead zone: no gradient ever flows,
  the adapter never moves (metrics identical to the no-adapter
  baseline at every checkpoint, d_loss pinned at exactly 2.0).
  BCE escapes the same init because its gradient is maximal at
  d~0. Verdict: relativistic hinge at margin 1.0 is dead on
  arrival in this host — the loss-shape axis is NOT ruled out,
  only this margin. Probe queued (wave 4): margin 0.1 variants
  (host cfg "margin", minimal addition) — if hinge then trains,
  the axis lives; the dead zone is the finding either way.
- **T12 xneut diverged worst-in-class (gap 171).** The
  mismatched-neutral auxiliary (weight 0.5) does not restrain
  the main term's shortcut; D wins the main comparison on
  magnitude and the aux term with it. Neutral-slot pairing
  pressure: ruled out as a stabilizer for the free critic.
- **T13 r1r2: the night's first real signal.** Trajectory
  0.2403 @250 (!), 0.2688 @500, 0.4272, 0.8097, 0.4690 — the
  free critic TEACHES at anchored-class level for ~250-500
  steps (0.2403 @250 vs anchored's own 0.2394 @250) under the
  R1+R2 penalty, then destabilizes mid-training and partially
  recovers. d_loss 0.135 / gap 3.80 at end: D is winning again
  late, but the penalty caps the damage (final 0.469 vs T1's
  16.6). R3GAN's claim survives contact: regularization, not
  architecture, is what lets the relativistic game teach. What
  fails is SUSTAINING it — dose (lambda) and D-timescale are
  the obvious next probes.
- **T14 sn-r1r2: 0.4268, noisy** (0.52/0.76/0.69/0.80/0.43) —
  better than SN alone (0.6479), consistent with penalty and
  Lipschitz bound blunting the same shortcut through different
  geometry; the oscillation says neither is dosed right yet.

**Standing picture after 14 tests:** every failure is the
distance-from-neutral shortcut or a dead/flat loss; every
success is a slope-limiter (SN, R1+R2) letting the game teach
briefly. The paired game's problem is not signal absence — T13
proves bar-class signal exists at @250 — it is that D's shortcut
gradient eventually outgrows every fixed dose of regularization
tried so far.

### Wave 3 — hypotheses (pre-registered; seed 20261204, era at launch)

- **T15 pair-local-con** (mismatched-TARGET negatives, w 0.5).
  Unlike xneut, the aux comparison (real vs wrong-row target,
  SAME neutral) is one the magnitude feature cannot cleanly
  win: both samples are genuine targets at similar distance
  from the neutral, so D must use row-specific fit. Addendum
  prediction stands: pair_id lifts SPECIFICALLY. Risk: the main
  term still separates (T12's lesson) — watch whether d_loss
  stays off 0 longer than T1's did.
- **T16 pair-local-sn-con.** SN + con: the two stabilizers that
  act on different terms (slope bound + pairing pressure).
  Prediction: best final of the con pair; if it also degrades,
  degradation is G-side, not D-side.
- **T17 pair-local-r1r2-l2** (lambda 0.5 -> 2.0; config
  addition). T13 dose-response: prediction — oscillation
  amplitude shrinks, the @250-class peak is retained longer,
  final < 0.469. If instead the peak dies, the penalty was
  already past optimum and T13's window was the dose's edge.
- **T18 pair-local-r1r2-dlr05** (d_lr_mult 0.5; config
  addition). Timescale instead of dose: prediction — slower
  destabilization, final between T13's peak and final; tests
  whether T13's mid-training blowup is D-speed or D-strength.
- **T19 pair-local-sn-lr006 / T20 pair-local-sn-dlr05 /
  T21 pair-local-sn-dsteps2** (dynamics grid on the SN form,
  from the original card). Predictions: lr006 flattens T2's
  slow degradation if it is timescale-driven; dlr05 similar via
  D only; dsteps2 (2 D steps) is the reverse dose — prediction:
  WORSE (more D pressure on a D-advantaged game), included as
  the directional control.
- **T22 pair-local-sn-mem** (pairs over [y, m_hat] vs
  [y_t, m_t]). The memory channel gives the pair a second,
  harder-to-shortcut component (predicted pass-2 memory is a
  768-dim structured object, not a magnitude). Prediction:
  pair_id and memory-channel learning beat T2; if the shortcut
  dominates both channels equally, no gain — that would bound
  the memory mechanism's value in pair form.

### ERA SWITCH (2026-12-05 ~00:0x MT)

**/tmp/pgan-libs162-fixed landed on pop-os: particlegan 0.16.2 +
core 0.16.0, engine import verified.** Waves 1-3 are PG 0.16.0
era; wave 4 onward runs PYTHONPATH=/tmp/pgan-libs162-fixed
(PG 0.16.2 era). Caveat recorded once: the paired host's training
path never calls the stock engine (self-contained host + torch),
so pair entries are era-insensitive by construction — the label
is kept for discipline and because the toy records it; stock-
engine entries (none this round so far) would be era-bound.

### Wave 3 — RESULTS (PG 0.16.0 era, seed 20261204)

| test | method | paired_mse | pair_id | cos | pooled | d_loss | score_gap |
|---|---|---|---|---|---|---|---|
| T15 | pair-local-con | 2.1650 | 0.465 | 0.762 | 0.6663 | 0.000 | 219.4 |
| T16 | pair-local-sn-con | 0.4199 | 0.585 | 0.931 | 0.0309 | 0.741 | 1.252 |
| T17 | pair-local-r1r2-l2 | 0.3591 | 0.587 | 0.937 | 0.0257 | 0.163 | 3.483 |
| T18 | pair-local-r1r2-dlr05 | 0.4103 | 0.577 | 0.928 | 0.0262 | 0.053 | 5.109 |
| T19 | pair-local-sn-lr006 | 0.7039 | 0.538 | 0.888 | 0.0448 | 0.502 | 1.427 |
| T20 | pair-local-sn-dlr05 | 0.6746 | 0.535 | 0.897 | 0.0557 | 0.475 | 1.488 |
| T21 | pair-local-sn-dsteps2 | 0.4612 | 0.581 | 0.921 | 0.0285 | 0.478 | 1.461 |
| T22 | pair-local-sn-mem | 0.3866 | 0.594 | 0.934 | 0.0560 | 1.102 | 0.423 |

**Analysis vs predictions:**
- **Dose beats timescale (T17 vs T18).** lambda 0.5 -> 2.0:
  final 0.469 -> 0.359, oscillation replaced by slow degradation,
  @250 peak retained (0.2421). Halving D's lr instead (T18):
  0.410, and D separates MORE by the end (d_loss 0.053, gap
  5.11) — the binding variable is penalty STRENGTH, not D speed.
  Dose-response is now a measured axis with two points; wave 4
  extends it (lambda 5).
- **Con: form-dependent (T15 vs T16).** On the free critic the
  mismatched-target term changes nothing (diverges, gap 219) —
  pairing pressure cannot act while the main term is shortcut-
  dominated. On SN it is the best SN final yet (0.4199, flattest
  trajectory, smallest SN gap 1.252, highest d_loss 0.741 =
  least confident D). BUT pair_id did NOT lift specifically
  (0.585, in family range 0.58-0.59): the addendum's pair_id
  prediction is NOT confirmed — con reads as another stabilizer,
  not as pairing signal. Honest negative for the contrastive
  hypothesis as implemented (weight 0.5, target slot).
- **T21 dsteps2 surprise:** 2 D steps IMPROVED the SN form
  (0.4612 vs T2 0.6479), against the pre-registered prediction.
  With D's function class bounded, extra D steps give G a more
  consistent (near-optimal bounded) critic — the reverse-dose
  logic only holds for unbounded critics. Directional control
  earned its keep.
- **T19/T20:** slowing lr (either side) does nothing for SN —
  its slow degradation is not timescale-driven.
- **T22 sn-mem:** y-channel 0.3866 (2nd-best SN final) with the
  smallest score_gap of the night (0.423) — the joint pair is
  genuinely harder to separate — BUT the memory channel itself
  failed: memory MSE 0.7806, far worse than the neutral-as-memory
  baseline 0.1101 (anchored form: 0.0202). In pair form the
  memory head is not taught; the y-gain may be a regularization
  side-effect of the harder critic task. Parked: mem does not
  compose in pair form as implemented.

**Pair-host finals ranking (22 tests):** r1r2-l2 0.3591 <
sn-mem 0.3866 < r1r2-dlr05 0.4103 < sn-con 0.4199 < sn-r1r2
0.4268 < sn-dsteps2 0.4612 < hinge DEAD < r1r2 0.4690 < sn
0.6479 < everything free/unpenalized (diverged 1.0-16.6).
Still 0.12 short of the pointwise winner (0.2381) — but the
r1r2 dose axis is live and pointing down.

### Wave 4 — hypotheses (pre-registered; PG 0.16.2 era, seed 20261204 unless noted)

- **T23 pair-local-r1r2-l5** (lambda 5.0; config addition).
  Dose continuation. Prediction: final < 0.359 with slower
  degradation if the axis holds; a flat ~0.45 stall would mean
  the penalty now starves D — either read is decisive.
- **T24 pair-local-r1r2-l2-dsteps2** (config addition). Compose
  the two independent wins (dose + T21's bounded-D consistency;
  here D is penalty-bounded, not SN-bounded). Prediction:
  final < 0.359 if the dsteps2 mechanism transfers.
- **T25 pair-local-hinge-m01 / T26 pair-local-sn-hinge-m01**
  (margin 0.1). Dead-zone probe. Risk noted in advance: init
  gaps ~0.013 < 0.1, so flatness may persist — if both are flat
  again, hinge is impractical at ANY margin above the init gap
  scale and the axis closes with the mechanism named.
- **T27 pair-local-sn-r1r2-l2** (config addition). Does the
  dose-response transfer across critic forms? Prediction:
  improves T14 (0.4268) toward ~0.36-0.40 if dose is form-
  independent.
- **T28 pair-local-r1r2-l2, seed 20261205.** Robustness of the
  standing best pair form (2nd seed; also first 0.16.2-era
  repeat of an 0.16.0-era arm — era caveat above applies).
- **T29 pair-local-r1r2-l2-con** (config addition). Pairing
  pressure on the best stabilized game. Prediction (sharpened
  by T16's negative): pair_id does NOT lift; if it does
  (> 0.62), con was masked by instability all along.
- **T30 pair-local-sn-noise01.** Last un-run dynamics arm from
  the original card (noise 0.1 on the fake). Prediction:
  mild smoothing ~T2; included for completeness of the grid.

### Wave 4 — RESULTS (PG 0.16.2 era, seed 20261204 unless noted)

| test | method | paired_mse | pair_id | cos | pooled | d_loss | score_gap |
|---|---|---|---|---|---|---|---|
| T23 | pair-local-r1r2-l5 | 0.3397 | 0.622 | 0.940 | 0.0236 | 0.311 | 2.726 |
| T24 | pair-local-r1r2-l2-dsteps2 | 0.5691 | 0.505 | 0.903 | 0.0385 | 0.248 | 3.849 |
| T25 | pair-local-hinge-m01 | 0.4634 | 0.581 | 0.922 | 0.1945 | 0.200 | 0.013 |
| T26 | pair-local-sn-hinge-m01 | 0.4634 | 0.581 | 0.922 | 0.1945 | 0.200 | 0.015 |
| T27 | pair-local-sn-r1r2-l2 | 0.6548 | 0.537 | 0.893 | 0.0333 | 0.463 | 1.572 |
| T28 | pair-local-r1r2-l2 (seed 20261205) | 0.4360 | 0.566 | 0.926 | 0.0198 | 0.212 | 2.937 |
| T29 | pair-local-r1r2-l2-con | 0.3283 | 0.619 | 0.943 | 0.0237 | 0.288 | 2.875 |
| T30 | pair-local-sn-noise01 | 0.5861 | 0.568 | 0.913 | 0.0315 | 0.492 | 1.475 |

**Analysis vs predictions:**
- **Dose axis: third point confirms, with diminishing returns**
  (T23): lambda 0.5/2/5 -> 0.469/0.359/0.340, pair_id rising
  0.594/0.587/0.622. The penalty is doing real work, but the
  trajectory still sags mid-late (0.250 @250 -> 0.423 @2000):
  dose slows the shortcut's return, it does not remove it.
- **dsteps2 does NOT transfer (T24, 0.5691):** the T21 win was
  SN-specific (bounded function class + more steps = consistent
  critic). On the penalty-bounded free critic, 2 D steps just
  give the shortcut more optimization per G step. Composition
  logic must be form-aware — noted for all later waves.
- **Hinge axis CLOSED (T25/T26):** margin 0.1 is still flat
  (d_loss pinned at exactly 2*margin, gap 0.013, baseline
  metrics at every checkpoint). As risk-noted: the dead zone
  swallows any margin above the init gap scale (~0.01); a
  margin below it makes the loss effectively linear, i.e. not
  the hinge regime at all. Relativistic hinge cannot start in
  this game. Mechanism named, axis closed, no more hinge tests.
- **Dose INVERTS on the SN form (T27, 0.6548 vs T14's 0.4268):**
  SN + lambda 2 destabilizes late (0.836 @2000). Penalty dose
  is form-specific: free critic wants more, SN critic wants
  less. (Consistent picture: SN already spends the stability
  budget; extra penalty distorts its critic.)
- **Con was masked by instability (T29 — prediction WRONG,
  happily):** on the lambda-2-stabilized game, con gives the
  best pair-host final of the night (0.3283) AND the pair_id
  lift the addendum predicted (0.619 vs T17's 0.587; T23's l5
  also 0.622). Pairing pressure is real signal once D cannot
  win on magnitude alone. T16's negative read is superseded:
  con is a signal term whose visibility is gated by stability.
- **Seed variance is large (T28):** r1r2-l2 seed05 = 0.4360 vs
  seed04 0.3591 (2-seed mean 0.398). All single-seed pair-host
  rankings inside ~0.08 are provisional; verification seeds
  matter more here than in the engine game.
- T30 noise01: no gain (0.5861); dynamics grid on SN is now
  complete and closed (lr/dlr/dsteps/noise all ~T2 or worse
  except dsteps2).

**Pair-host best after 30 tests:** r1r2-l2-con 0.3283 / 0.619,
then r1r2-l5 0.3397 / 0.622, r1r2-l2 0.3591 (2-seed 0.398).
Gap to the pointwise winner (0.2381): ~0.09. The frontier is
now: stabilize + pair (con) + dose, composed.

### Wave 5 — hypotheses (pre-registered; PG 0.16.2 era)

- **T31 pair-local-r1r2-l5-con.** The two live axes composed.
  Prediction: best final yet (< 0.328) if dose and pairing
  pressure are additive; pair_id >= 0.62.
- **T32 pair-local-r1r2-l2-con, seed 20261205.** Robustness of
  the standing best pair form (expect regression toward ~0.40
  per T28's variance read).
- **T33 pair-local-r1r2-l5, seed 20261205.** Same for the dose
  leader (no con).
- **T34 pair-local-sn-r1r2-con** (SN + lambda 0.5 + con).
  Given T27's inversion, SN gets the LOW dose. Prediction:
  ~T16 (0.4199) or modestly better; tests whether con's signal
  shows on the SN family at its tolerated dose.
- **T35 pair-local-r1r2-l2-xneut.** The other pairing slot on
  the stabilized game (xneut was useless on the free critic,
  T12). Post-T29 prediction revised: may now add signal like
  con did; watch pair_id.
- **T36 pair-local-r1r2-l2-con-lr024 / T37 ...-lr006.**
  G-timescale pair on the best form (host lr drives G; D gets
  lr x d_lr_mult). Late degradation = D re-separating; if G is
  simply slower, lr024 lets it keep up (prediction: flatter
  late trajectory); lr006 is the directional control
  (prediction: worse). 
- **T38 pair-local-r1r2-l10.** Dose endpoint: is lambda 5 still
  on the slope? Prediction: ~flat vs T23 or first sign of
  D-starvation (paired stalls high, gap -> small, d_loss up).

### Wave 5 — RESULTS (PG 0.16.2 era)

| test | method | seed | paired_mse | pair_id | cos | pooled | d_loss | gap |
|---|---|---|---|---|---|---|---|---|
| T31 | pair-local-r1r2-l5-con | 04 | 0.3307 | 0.618 | 0.943 | 0.0216 | 0.527 | 1.994 |
| T32 | pair-local-r1r2-l2-con | 05 | 0.4633 | 0.609 | 0.925 | 0.0276 | 0.342 | 2.773 |
| T33 | pair-local-r1r2-l5 | 05 | 0.3718 | 0.596 | 0.938 | 0.0243 | 0.377 | 2.123 |
| T34 | pair-local-sn-r1r2-con | 04 | 0.4008 | 0.570 | 0.933 | 0.0204 | 0.727 | 1.290 |
| T35 | pair-local-r1r2-l2-xneut | 04 | 0.3432 | 0.618 | 0.944 | 0.0234 | 0.253 | 3.233 |
| T36 | pair-local-r1r2-l2-con-lr024 | 04 | 0.4222 | 0.600 | 0.928 | 0.0280 | 0.336 | 2.724 |
| T37 | pair-local-r1r2-l2-con-lr006 | 04 | 0.3535 | 0.595 | 0.938 | 0.0254 | 0.172 | 3.717 |
| T38 | pair-local-r1r2-l10 | 04 | 0.4587 | 0.587 | 0.921 | 0.0544 | 0.481 | 2.055 |

**Analysis vs predictions:**
- **Dose axis turns at lambda 10 (T38):** the dose curve is now
  0.5/2/5/10 -> 0.469/0.359/0.340/0.459. Optimum in [2,5];
  lambda 10 starves D (d_loss 0.481, pooled blows to 0.054).
  Dose axis: mapped, closed.
- **Dose + con do not stack (T31 ~= T29 ~= T23):** l5-con
  0.3307, l2-con 0.3283, l5 0.3397 — one plateau ~0.33 for the
  free-critic family however the stabilizers are combined.
- **Both pairing slots work once stabilized (T35):** xneut on
  the lambda-2 game = 0.3432 / pair_id 0.618, comparable to con.
  Pairing pressure is a real, small (~0.02-0.03), slot-agnostic
  term — visible only when D cannot win on magnitude.
- **Seed variance (T32/T33):** l2-con 2-seed mean 0.396
  (0.328/0.463); l5 2-seed mean 0.356 (0.340/0.372) — l5 is the
  more seed-robust of the two leaders.
- **G-timescale (T36/T37):** faster G wrecks the early game
  (0.579 @250); slower G gives the night's best @250 peak
  (0.2296) but still degrades to 0.354. Neither cures.
- **THE reproducible phenomenon of the round:** every
  r1r2-family run, every seed, peaks at paired 0.230-0.250 at
  step 250 (0.2421, 0.2504, 0.2379, 0.2484, 0.2391, 0.2296...)
  — pointwise-winner quality, at checkpoint, reproducibly —
  then degrades to 0.33-0.46 by step 3000 as the score gap
  reopens (1 -> 3+). The paired game LEARNS the pairing fast
  and then UNLEARNS it: late-training D finds residual
  differences between the converged G's outputs and targets
  (increasingly artifact/noise directions, not pairing
  directions) and G chases them. Holding the peak, not reaching
  it, is the whole remaining problem in this host.

### Wave 6 — hypotheses (pre-registered; PG 0.16.2 era)

- **T39/T40: 3-seed completion** for l2-con and l5
  (seed 20261206). Expect means ~0.39 / ~0.35 — no board claim
  is in reach (bar for the lead is a 3-seed mean < 0.2381);
  these pin the report's numbers.
- **T41 con dose up (cross 1.0) / T42 con dose down (0.25)**
  on r1r2-l2: bracket the pairing-pressure term. Prediction:
  w10 flat-or-worse (aux term starts to dominate the main
  comparison), w025 ~T17 (term too weak to see).
- **T43 both slots (con + xneut on l2).** Prediction: ~T29 —
  the two slots pressure the same relation; if it clearly
  beats both singles, the pressures are complementary.
- **T44 r1r2-l35-con:** dose fine point between 2 and 5 with
  con. Prediction: ~0.33 plateau (the family ceiling).
- **T45 r1r2-l2-con-dlr01 (d_lr_mult 0.1).** The last cheap
  "hold the peak" candidate: a near-frozen D after early
  learning. T18's dlr05 paradox (D separated MORE at half
  speed) predicts failure; if dlr01 instead flattens the late
  trajectory, D-speed was the degradation driver after all and
  T18's read was dose-confounded.
- **T46 r1r2-l2-con-noise01.** Instance noise on the fake:
  smooths the exact artifact signature D overfits to.
  Prediction: modest flattening at best (engine-side noise
  hurt the pointwise game, iter 2 — but that noise entered
  through a different game).

### Wave 6 — RESULTS (PG 0.16.2 era)

| test | method | seed | paired_mse | pair_id | cos | pooled | d_loss | gap |
|---|---|---|---|---|---|---|---|---|
| T39 | pair-local-r1r2-l2-con | 06 | 0.4403 | 0.589 | 0.926 | 0.0253 | 0.370 | 2.468 |
| T40 | pair-local-r1r2-l5 | 06 | 0.4747 | 0.566 | 0.919 | 0.0394 | 0.322 | 2.720 |
| T41 | pair-local-r1r2-l2-con-w10 | 04 | 0.4019 | 0.607 | 0.931 | 0.0201 | 0.250 | 2.954 |
| T42 | pair-local-r1r2-l2-con-w025 | 04 | 0.4591 | 0.563 | 0.921 | 0.0335 | 0.262 | 3.621 |
| T43 | pair-local-r1r2-l2-both | 04 | 0.4873 | 0.617 | 0.924 | 0.0197 | 0.391 | 2.601 |
| T44 | pair-local-r1r2-l35-con | 04 | 0.2977 | 0.624 | 0.947 | 0.0178 | 0.358 | 2.767 |
| T45 | pair-local-r1r2-l2-con-dlr01 | 04 | 0.4833 | 0.556 | 0.915 | 0.0312 | 0.113 | 3.748 |
| T46 | pair-local-r1r2-l2-con-noise01 | 04 | 0.2686 | 0.639 | 0.953 | 0.0199 | 0.259 | 2.951 |

**3-seed standings (finals):** r1r2-l5 mean **0.3954 / 0.595**
(0.340/0.372/0.475); r1r2-l2-con mean **0.4107 / 0.605**
(0.328/0.463/0.440). Neither approaches the board bar
(3-seed < 0.2381) — no leader change. **But the @250 peaks are
seed-invariant to three decimals** (l2-con: 0.2391/0.2379/0.2367;
l5: 0.2500/0.2484/0.2528): the peak is a property of the
formulation, the FINAL is a property of the seed's late-training
noise. That asymmetry is itself the round's cleanest measurement.

**Analysis vs predictions:**
- **Con dose bracketed (T41/T42):** w1.0 and w0.25 both worse
  than w0.5 (0.402/0.459 vs 0.328). Optimum at 0.5, axis closed.
- **Both slots together hurt (T43, 0.4873):** con + xneut are
  NOT complementary — combined pairing pressure distorts the
  main game. Closed.
- **Dose fine point wins (T44):** lambda 3.5 + con = 0.2977,
  new best pair-host final, best pooled (0.0178). Needs seeds.
- **dlr01 resolves the T18 paradox (T45):** final is poor
  (0.4833) but the TRAJECTORY is the finding — 0.2454 @250,
  0.2271 @500, **0.2267 @1000** (below the pointwise winner's
  final, at checkpoint, in the pair host), then blow-up
  1000->2000. A near-frozen D holds the peak ~4x longer
  (onset 250 -> 1000+). Degradation onset scales with D's
  adaptation speed: the late failure IS D continuing to adapt
  against a converged G. T18's dlr05 "D separated more" read
  was the same effect at a dose too weak to see the hold phase.
- **Instance noise is a real hold (T46):** noise 0.1 on the
  fake = 0.2686, 2nd-best final, best pair_id of the night
  (0.639), best cosine (0.953). Blurring the fake's exact
  signature blunts D's artifact-overfitting, as hypothesized —
  magnitude underestimated in the prediction.

**Frontier after 46 tests:** three INDEPENDENT hold mechanisms
now measured — penalty dose (lambda ~3.5), pairing pressure
(con w0.5), D-slowing (dlr01), fake-noise (0.1). Wave 7 composes
them and verifies T44/T46.

### Wave 7 — hypotheses (pre-registered; PG 0.16.2 era, seed 20261204 unless noted)

- **T47/T48 r1r2-l35-con seeds 05/06:** verify the best form.
  Expect means ~0.36-0.41 per family variance; the claim at
  stake is only "best pair form", not the board.
- **T49 r1r2-l2-con-noise01 seed 05:** verify the noise form.
- **T50 r1r2-l35-con-noise01:** dose + con + noise composed.
  Prediction: <= 0.27 if holds are independent.
- **T51 r1r2-l2-con-dlr01-noise01:** slow-D + noise composed.
  Prediction: peak held past 1000 AND final <= 0.27.
- **T52 r1r2-l2-con-dlr003 (d_lr_mult 0.03):** does the hold
  extend to 3000? Prediction: either final ~0.25 (hold
  completes) or the peak arrives late/flat (D never catches
  up) — both are decisive for the D-adaptation theory.
- **T53 r1r2-l35-con-dlr01:** best dose + slow D (no noise).
- **T54 noise dose bracket on l2-con: noise 0.2 (T54) and
  0.05 (T55-slot)** — wait, 8 slots: T47,T48,T49,T50,T51,T52,
  T53 + ONE of the noise doses (0.2). The 0.05 dose goes to
  wave 8. Prediction for 0.2: over-smoothing — D loses the
  pairing signal too, pair_id drops.

### Wave 7 — RESULTS (PG 0.16.2 era)

| test | method | seed | paired_mse | pair_id | cos | pooled | d_loss | gap |
|---|---|---|---|---|---|---|---|---|
| T47 | pair-local-r1r2-l35-con | 05 | 0.2974 | 0.650 | 0.950 | 0.0192 | 0.377 | 2.553 |
| T48 | pair-local-r1r2-l35-con | 06 | 0.3919 | 0.637 | 0.941 | 0.0191 | 0.402 | 2.394 |
| T49 | pair-local-r1r2-l2-con-noise01 | 05 | 0.3736 | 0.657 | 0.938 | 0.0218 | 0.308 | 3.093 |
| T50 | pair-local-r1r2-l35-con-noise01 | 04 | 0.2945 | 0.617 | 0.948 | 0.0199 | 0.408 | 2.350 |
| T51 | pair-local-r1r2-l2-con-dlr01-noise01 | 04 | 0.4883 | 0.587 | 0.916 | 0.0460 | 0.044 | 4.908 |
| T52 | pair-local-r1r2-l2-con-dlr003 | 04 | 0.2316 | 0.690 | 0.960 | 0.0217 | 0.236 | 3.119 |
| T53 | pair-local-r1r2-l35-con-dlr01 | 04 | 0.3705 | 0.616 | 0.935 | 0.0383 | 0.312 | 2.608 |
| T54 | pair-local-r1r2-l2-con-noise02 | 04 | 0.2847 | 0.641 | 0.950 | 0.0198 | 0.219 | 2.956 |

**l35-con 3-seed verified: mean 0.3290 / pair_id 0.637**
(0.2977/0.2974/0.3919) — best verified pair form of the round,
still 0.09 above the board bar. No leader change.

**T52 IS THE ROUND'S DISCOVERY.** dlr003 (D at 3% of G's lr)
inverts the universal trajectory: 0.6305 @250 -> 0.4632 ->
0.2949 -> 0.2580 -> **0.2316 @3000, monotonically improving,
never degrading** — final below the pointwise winner's
single-seed 0.2332, pair_id 0.690 above the 0.675 gate, best
cosine of the round (0.960). With D nearly frozen there is no
early peak to hold: G learns slowly against a slowly-adapting
critic and the game simply never enters the degradation
regime. This decides the mechanism question the round has
been circling: **the paired game's late failure is D's
continued adaptation against a converged G** (D re-separates
on artifact directions; onset time scales inversely with
d_lr: dlr 1.0 -> ~250 steps, 0.1 -> ~1000, 0.03 -> >3000).
R3GAN's local-convergence framing made this prediction
available in advance; the dose-response across dlr
{1.0, 0.5, 0.1, 0.03} is the measurement.

Also: T51/T53 (dlr01 +/- noise) both show the hold-then-blow
shape (peak held to ~1000 at 0.226-0.228, then failure) —
the dlr01 edge is a cliff, not a plateau, and noise does not
compose with slow-D (T51 worst of the holds). T50: noise does
not stack on l35 either. Noise axis: single-form effect only
(T46), closed.

### Wave 8 — hypotheses (pre-registered; PG 0.16.2 era)

- **T55/T56 dlr003 seeds 05/06 (verification).** If the
  monotone trajectory is formulation-driven, seeds land
  0.23-0.30 and the 3-seed mean may cross the board bar
  (< 0.2381, pair_id >= 0.675). Seed variance has bitten
  every other form; this is the test of whether slow-D also
  tames variance (its @250 values will be HIGH — slow start
  is expected and is not failure).
- **T57 dlr003 at 6000 steps (seed 04).** Still improving at
  3000 -> prediction: final < 0.2316; if so, the binding
  constraint on this form was the step budget, and the
  campaign's 3000-step convention itself gets a caveat in
  the report.
- **T58 dlr006 (d_lr_mult 0.06).** Locates the timescale
  edge between dlr01's cliff (~1000) and dlr003's clean run:
  prediction — hold extends past 2000, mild late sag.
- **T59 dlr0015 (0.015).** The other direction: prediction —
  still improving at 3000 but ABOVE T52 (D too slow to teach
  within budget); the timescale optimum is where D's
  learning time matches the budget.
- **T60 l35-con-dlr003.** Was lambda 3.5 only compensating
  for fast D? Prediction: ~T52 or worse (over-penalized at
  slow D).
- **T61 dlr003-noise01.** Noise conflicted at dlr01 (T51);
  at dlr003 D is too slow to overfit artifacts anyway —
  prediction: neutral (~T52).
- **T62 r1r2-l2-dlr003 (NO con).** Isolates con at slow D:
  if T62 ~= T52, con was a fast-D compensator and the pure
  form is (RpGAN + R1R2 + slow D); if worse by ~0.03, con is
  signal in its own right.

### Wave 8 — RESULTS (PG 0.16.2 era)

| test | method | seed/steps | paired_mse | pair_id | cos | pooled | d_loss | gap |
|---|---|---|---|---|---|---|---|---|
| T55 | pair-local-r1r2-l2-con-dlr003 | 05 | 0.2543 | 0.692 | 0.957 | 0.0265 | 0.241 | 3.084 |
| T56 | pair-local-r1r2-l2-con-dlr003 | 06 | 0.2467 | 0.682 | 0.958 | 0.0352 | 0.148 | 3.503 |
| T57 | pair-local-r1r2-l2-con-dlr003 | 04 / 6000 steps | 0.3467 | 0.608 | 0.940 | 0.0296 | 0.093 | 4.001 |
| T58 | pair-local-r1r2-l2-con-dlr006 | 04 | 0.3728 | 0.586 | 0.934 | 0.0249 | 0.100 | 4.111 |
| T59 | pair-local-r1r2-l2-con-dlr0015 | 04 | 0.2729 | 0.628 | 0.953 | 0.0218 | 0.280 | 2.849 |
| T60 | pair-local-r1r2-l35-con-dlr003 | 04 | 0.2379 | 0.680 | 0.959 | 0.0229 | 0.328 | 2.676 |
| T61 | pair-local-r1r2-l2-con-dlr003-noise01 | 04 | 0.2345 | 0.672 | 0.959 | 0.0211 | 0.235 | 3.154 |
| T62 | pair-local-r1r2-l2-dlr003 (no con) | 04 | 0.2435 | 0.675 | 0.958 | 0.0251 | 0.235 | 2.918 |

**dlr003 3-SEED VERIFIED: mean paired_mse 0.2442, pair_id
0.688** (finals 0.2316 / 0.2543 / 0.2467 — sigma 0.011, the
tightest spread of any pair form; fast-D forms ran sigma ~0.07).
Pair_id gate passed (0.688 >= 0.675); paired mean misses the
overall-lead bar (< 0.2381) by 0.006. **No leader change** —
but this is the first pair form in the pointwise winner's
class, verified.

**Analysis vs predictions:**
- **The win is budget-matched, not an equilibrium (T57):**
  at 6000 steps the same run degrades (0.2316 @3000 -> 0.44
  @4500 -> 0.3467 @6000, d_loss 0.093 = D fully separated).
  Slow D DELAYS ruin; it does not abolish it. Onset scales
  with 1/dlr (dlr 1.0: <250; 0.1: ~1000-2000; 0.06: ~2000-3000
  (T58 peaked 0.2269 @2000 then fell); 0.03: ~3000-4500;
  0.015: >3000, still improving (T59)). The formulation law
  of the round: **choose d_lr so D's ruin time lands just
  past the training budget** — at the campaign's standard
  3000 steps, dlr 0.03 is that point. Stated honestly: this
  is a timescale-matched recipe, and its number is
  budget-relative.
- **At slow D, the other knobs go quiet (T60/T61/T62):**
  lambda 3.5 (0.2379), noise (0.2345), no-con (0.2435) all
  land within ~0.01 of plain dlr003 (0.2316). Con and dose
  were compensating for fast D; at the right timescale the
  minimal form — **paired RpGAN + R1+R2 (lambda 2) + slow D
  (dlr 0.03), free local pair critic** — is the whole recipe.
  Mikkel's critic form was never the problem; its training
  timescale was.
- Seed variance collapses at slow D (finals spread 0.023 vs
  0.135 for l2-con at dlr 1.0): D-adaptation was also the
  variance source.

### Wave 9 — hypotheses (pre-registered; PG 0.16.2 era)

- **T63 pair-local-sn-dlr003** (SN critic, dlr 0.03, no
  penalty). Does slow D rescue the SN form too? Prediction:
  SN's own slow degradation was also D-adaptation — lands
  ~0.30-0.40 (SN family ran worse all night); if it lands
  ~0.24, the timescale law is critic-agnostic.
- **T64 pair-local-r1r2-l2-dlr003-mem** (memory pairs at slow
  D). The memory channel failed at fast D (T22: mem MSE
  0.7806 vs 0.1101 neutral baseline). Prediction: at dlr003
  the channel finally learns (mem MSE < 0.1101); whether it
  approaches the anchored form's 0.0202 is the real question
  for the production formulation.
- **T65 pair-local-r1r2-l2-con-dlr0045.** Pinpoints the cliff
  between 0.03 (clean) and 0.06 (sags at 2000-3000).
  Prediction: onset ~3000, final ~0.28-0.33.
- **T66 dlr0015 at 6000 steps.** Budget-matching check:
  prediction — lands ~0.24 (dlr003's 3000-step value at
  double budget), confirming ruin-time scaling.
- **T67 CONTROL (stock engine): direct-local-sn-sigma05 with
  d_lr_mult 0.03** (config addition mirroring the winner's
  recipe + the pair form's timescale). The honesty control:
  if the pointwise winner ALSO drops to ~0.23 at dlr003,
  "slow D" is a universal GAN-training fact and the pair
  form's specific contribution shrinks to parity-at-equal-
  dynamics; if it stays ~0.26+, the pair form + slow D is
  doing something the pointwise game cannot. Prediction:
  pointwise improves somewhat (its degradation was also
  D-driven in Phase 2) but stays above the pair form — its
  @250-peak-then-degrade shape had a different (saturation)
  component the SN already handles.
- **T68 dlr003 seed 20261207 (4th seed, l2-con form).**
  Tightens the verified mean for the report.
- **T69 l35-con-dlr003 seed 20261205.** Second seed for the
  dose variant at slow D.
- **T70 pair-global-r1r2-dlr003.** Form-generality: the worst
  critic (global, diverged at 10.19) + penalty + slow D.
  Prediction: rescued from divergence but stays >> local
  (credit assignment still binds) — if it lands ~0.25, the
  timescale law overrides even critic structure.

### Wave 9 — RESULTS (PG 0.16.2 era; T70 crashed once on a host
bug — PairGlobal construction keyed on the exact method name;
fixed minimally to startswith("pair-global"), re-run, crash
does not count)

| test | method | paired_mse | pair_id | cos | pooled | d_loss | gap |
|---|---|---|---|---|---|---|---|
| T63 | pair-local-sn-dlr003 | 0.4785 | 0.561 | 0.922 | 0.0397 | 0.599 | 1.153 |
| T64 | pair-local-r1r2-l2-dlr003-mem | 0.3225 | 0.613 | 0.943 | 0.0243 | 0.127 | 3.620 |
| T65 | pair-local-r1r2-l2-con-dlr0045 | 0.2554 | 0.657 | 0.956 | 0.0284 | 0.126 | 3.494 |
| T66 | pair-local-r1r2-l2-con-dlr0015 @6000 | 0.5771 | 0.572 | 0.902 | 0.0787 | 0.064 | 4.641 |
| T67 | CONTROL direct-local-sn-sigma05-dlr003 (engine) | 0.2522 | 0.670 | 0.956 | 0.0166 | 0.635 | — |
| T68 | pair-local-r1r2-l2-con-dlr003 (seed 07) | 0.2396 | 0.710 | 0.960 | 0.0193 | 0.289 | 3.086 |
| T69 | pair-local-r1r2-l35-con-dlr003 (seed 05) | 0.2350 | 0.706 | 0.960 | 0.0234 | 0.320 | 2.902 |
| T70 | pair-global-r1r2-dlr003 | 1.2020 | 0.508 | 0.843 | 0.1177 | 0.110 | 3.807 |

**Analysis vs predictions:**
- **Slow D is free-critic-specific (T63):** SN at dlr003 is
  doubly weakened (bounded class + slow adaptation) — 0.4785,
  gap only 1.15, D never becomes a useful teacher. The
  timescale law's scope: the critic must be able to separate
  in principle; slowing only helps when separation is the
  failure mode.
- **Memory channel: pair form cannot teach it (T64).** Even
  at dlr003, memory MSE 0.4429 — far worse than the neutral
  baseline (0.1101), nowhere near the anchored form's 0.0202.
  The y-channel still learns (0.3225). Whatever the pair
  critic extracts from the joint [y, m] pair, it does not
  pressure m toward the teacher's pass-2 memory. For the
  production question this is a clean negative: if the
  memory channel matters, the anchored/memory form keeps
  its reason to exist; the pure pair form teaches responses,
  not memories.
- **Ruin-time law, quantitative (T65/T66):** dlr0045 onset
  ~2000-3000 (peaks 0.2301 @2000, sags to 0.2554); dlr0015
  reaches 0.2543 @4500 then ruins by 6000. Ruin time grows
  as dlr shrinks, roughly linearly in 1/dlr over the
  measured range (0.06: ~2500; 0.045: ~2500-3000; 0.03:
  ~3000-4500; 0.015: ~4500-6000). The cliff between "clean
  at 3000" and "sags at 3000" sits between dlr 0.03 and
  0.045.
- **THE CONTROL (T67): slow D does NOT help the pointwise
  winner.** direct-local-sn-sigma05 at d_lr_mult 0.03
  (stock engine, 0.16.2 era): 0.2522 / 0.670 — WORSE than
  the winner at its own dynamics (seed04 0.2332; 3-seed
  0.2381 / 0.697), trajectory flat ~0.25 from @500. So the
  dlr003 effect is specific to the paired host's failure
  mode (D re-separation on the pair shortcut), not a
  universal GAN tonic. At matched dynamics the comparison
  is: pair form at dlr003 = 0.2442 (3-seed) vs pointwise
  winner at dlr003 = 0.2522 (1 seed) vs pointwise winner
  at its own dynamics = 0.2381 (3-seed). **The paired form,
  correctly timescaled, reaches parity with the pointwise
  breakthrough — Mikkel's formulation claim is sustained;
  it does not exceed it on this toy at this budget.**
- **T68: dlr003 4-seed mean 0.2430 / pair_id 0.694**
  (0.2316/0.2543/0.2467/0.2396 — spread 0.023).
- **T69 sets up a possible board change:** l35-con-dlr003
  now has seeds 0.2379 / 0.2350 (mean 0.2365, pair_id
  0.693 avg). ONE more seed (20261206) decides whether a
  pairwise arm takes the overall lead under the board rule
  (3-seed mean < 0.2381, pair_id >= 0.675): it needs
  seed06 <= 0.2414.
- **T70: slow D does not rescue the global critic** (1.202,
  chaotic). Per-position structure is a necessary condition
  for everything in this round.

### Wave 10 — hypotheses (pre-registered; PG 0.16.2 era)

- **T71 l35-con-dlr003 seed 20261206** — the board-change
  seed (needs <= 0.2414 for the lead; pair_id gate already
  passing on both prior seeds). Prediction: lands
  0.235-0.255; a coin-flip by the family's variance.
- **T72 l35-con-dlr003 seed 20261207** — 4th seed either way.
- **T73 r1r2-l2-dlr003 (minimal form) seed 20261205** —
  2nd seed for the no-con minimal recipe.
- **T74 r1r2-l2-con-dlr002 (d_lr_mult 0.02).** Between
  0.015 (undertaught at 3000: 0.2729) and 0.03 (0.2442):
  prediction ~0.24-0.26, still improving at 3000.
- **T75 r1r2-l2-con-dlr003-lr006 (G lr halved).** G-side
  budget interaction: prediction — same shape, lands
  higher (~0.27): less G progress per unit D-ruin-time.
- **T76 l35-con-dlr003 at 4500 steps (seed 04).** Onset
  check for the dose variant: prediction — sags after
  3000 like T57 (ruin ~3000-4500).
- **T77 r1r2-l5-con-dlr003.** Third dose point at slow D
  (l2 0.2316 / l35 0.2379 on seed 04): prediction ~flat,
  completing the "dose goes quiet" claim.
- **T78 r1r2-l2-con-dlr003 seed 20261208.** 5th seed of the
  headline form — the report's verified number gets n=5.

### Wave 10 — RESULTS (PG 0.16.2 era)

| test | method | seed/steps | paired_mse | pair_id | cos | pooled |
|---|---|---|---|---|---|---|
| T71 | pair-local-r1r2-l35-con-dlr003 | 06 | 0.2674 | 0.672 | 0.955 | 0.0429 |
| T72 | pair-local-r1r2-l35-con-dlr003 | 07 | 0.2265 | 0.721 | 0.962 | 0.0206 |
| T73 | pair-local-r1r2-l2-dlr003 | 05 | 0.2465 | 0.700 | 0.958 | 0.0248 |
| T74 | pair-local-r1r2-l2-con-dlr002 | 04 | 0.2598 | 0.637 | 0.955 | 0.0221 |
| T75 | pair-local-r1r2-l2-con-dlr003-lr006 | 04 | 0.2706 | 0.633 | 0.953 | 0.0193 |
| T76 | pair-local-r1r2-l35-con-dlr003 | 04 / 4500 | 0.5793 | 0.579 | 0.904 | 0.0441 |
| T77 | pair-local-r1r2-l5-con-dlr003 | 04 | 0.2293 | 0.689 | 0.960 | 0.0230 |
| T78 | pair-local-r1r2-l2-con-dlr003 | 08 | 0.2475 | 0.704 | 0.956 | 0.0229 |

**No board change.** l35-con-dlr003 3-seed mean = **0.2468**
(pair_id 0.686) — seed06 (0.2674) kept it above the 0.2381
line; 4-seed mean 0.2417 / 0.695. l2-con-dlr003 5-seed mean
= **0.2439 / 0.696** (finals 0.2316-0.2543, spread 0.023).
The slow-D pair family verifies as a class at **0.242-0.247
paired / ~0.69 pair_id** — statistical parity with the
pointwise winner (0.2381 / 0.697) and the anchored leaders
(0.2360), short of the overall lead by ~0.004-0.009 on the
mean. Predictions held throughout (dlr002 between, lr006
worse, 4500-step ruin for the dose variant, dose flat at
slow D: l2/l35/l5 seed-04 finals 0.2316/0.2379/0.2293).

### Wave 11 — hypotheses (pre-registered; PG 0.16.2 era)

Verification deepening for the three slow-D variants — the
board protocol applied to the one variant (l5-con-dlr003,
seed-04 0.2293) whose 3-seed mean could still cross:
- **T79-T82 l5-con-dlr003 seeds 05/06/07/08.** Expect
  regression toward the family mean (~0.24); the 3-seed
  (04/05/06) mean takes the overall lead iff it lands
  < 0.2381 with pair_id >= 0.675.
- **T83 l2-dlr003 (minimal form) seed 06** — completes its
  3-seed (expect ~0.245).
- **T84 l35-con-dlr003 seed 08** — n=5 for that variant.
- **T85 l2-con-dlr002 seed 05** — 2nd seed for the 0.02
  timescale point.
- **T86 l2-con-dlr003 seed 09** — n=6 for the headline form;
  the report's final verified number.

### Wave 11 — RESULTS (PG 0.16.2 era; verification deepening)

| form | seeds (paired_mse) | 3-seed mean (04/05/06) | n-seed mean | pair_id (n) |
|---|---|---|---|---|
| r1r2-l5-con-dlr003 | 0.2293/0.2353/0.2625/0.2239/0.2365 | 0.2424 | **0.2375 (n=5)** | 0.705 |
| r1r2-l35-con-dlr003 | 0.2379/0.2350/0.2674/0.2265/0.2420 | 0.2468 | 0.2418 (n=5) | 0.698 |
| r1r2-l2-con-dlr003 | 0.2316/0.2543/0.2467/0.2396/0.2475/0.2355 | 0.2442 | 0.2425 (n=6) | 0.696 |
| r1r2-l2-dlr003 (minimal) | 0.2435/0.2465/0.2661 | 0.2521 | — | 0.675 |

**Board verdict, stated precisely:** under the board's own
protocol (the canonical 3 seeds 20261204/05/06), NO pairwise
arm takes the overall lead — the best 3-seed mean is
l5-con-dlr003's 0.2424 vs the bar < 0.2381. With deeper
sampling the same form's 5-seed mean is 0.2375 (pair_id
0.705), i.e. the paired family's most precise estimate sits
ON the pointwise winner's number (0.2381) — parity, verified
three ways, not a takeover. Claiming the lead by swapping in
the friendlier seed set would be protocol-shopping; the
ledger records both numbers and the distinction.

**Round-2 formulation, final form:** Mikkel's relativistic
paired critic D([G(n),n],[t,n]) (free per-position critic) +
paired RpGAN loss + zero-centered R1+R2 (lambda 2-5) +
contrastive mismatched-target term (w 0.5, optional at slow
D) + **critic lr = 3% of generator lr**, 3000 steps. Verified
class: paired_mse 0.238-0.244, pair_id ~0.70 — equal to the
teacher-anchored leaders (0.2360) and the pointwise direct
winner (0.2381) within noise, with NO teacher anchor, NO
residual/diff term, and NO regression loss anywhere.

### Wave 12 — deepening (PG 0.16.2 era; seeds 20261210-12)

| form | n | paired_mse mean ± sd | pair_id mean |
|---|---|---|---|
| r1r2-l5-con-dlr003 | 8 | 0.2404 ± 0.0125 | 0.703 |
| r1r2-l2-con-dlr003 | 9 | 0.2487 ± 0.0128 | 0.689 |
| r1r2-l35-con-dlr003 | 7 | 0.2530 ± 0.0325 | 0.688 |

With deeper sampling the three slow-D variants converge to
one class (~0.240-0.253, pair_id ~0.69-0.70): no dose variant
separates from the pack (l35 seed-11 drew a 0.327 outlier —
recorded, not trimmed). The family's central estimate sits
within ~1 sd of the pointwise winner's 0.2381 on both metrics.
Parity is the stable read; further waves only tighten it.

### Wave 13 — deepening (PG 0.16.2 era; seeds 20261212-16)

| form | n | paired_mse mean ± sd | pair_id mean | range |
|---|---|---|---|---|
| r1r2-l5-con-dlr003 | 12 | 0.2436 ± 0.0173 | 0.699 | 0.221-0.285 |
| r1r2-l2-con-dlr003 | 12 | 0.2477 ± 0.0115 | 0.693 | 0.232-0.274 |
| r1r2-l35-con-dlr003 | 8 | 0.2535 ± 0.0304 | 0.689 | 0.227-0.327 |

The three variants are one class. Against the pointwise
winner (0.2381 / 0.697, n=3) the pair family's pair_id is
equal-or-better at every n; paired_mse sits ~0.006-0.016
above it, inside the family's own sd. Verdict stable:
**parity, not takeover** — and the remaining waves are
verification cadence only; no new mechanism questions are
open inside the host's config surface. (Named future work,
needs host features beyond config: periodic critic reset /
two-phase D schedule to test whether ruin is D-weight or
D-optimizer-state driven; batch-size axis; critic width.)

### Wave 14 — hypotheses (pre-registered; PG 0.16.2 era)

- **T87-T90 l35-con-dlr003 seeds 13-16** — brings that
  variant to n=12 like the others. Expect mean ~0.245-0.255.
- **T91 r1r2-l2-con-dlr003-dsteps2** (config addition) —
  effective-adaptation-rate probe: dsteps 2 at dlr 0.03
  should behave like dlr ~0.06 IF ruin tracks total D
  adaptation (lr x steps). Prediction: late sag, final
  ~0.30-0.37 (cf. dlr006's 0.3728). If it instead matches
  dlr003's clean 0.24, the law is about per-step lr, not
  cumulative adaptation — a real functional-form test.
- **T92/T93 l5-con-dlr003 seed 17, l2-con-dlr003 seed 17**
  — cadence verification (n=13 each).

### Wave 14 — RESULTS (PG 0.16.2 era)

- **T91 effective-rate probe (dlr003 + dsteps2): 0.9766** —
  trajectory 0.508/0.265/**0.2291 @1000**/0.281/0.977, d_loss
  0.059 (total separation at the end). Doubling D STEPS at
  dlr 0.03 is far more damaging than doubling D LR (dlr006:
  0.3728): ruin tracks D adaptation, but steps are the
  harsher currency — plausibly because extra D steps also
  halve G's relative adaptation share. The ruin law's
  functional form is therefore not a clean lr x steps
  product; per-step critic lr is the controllable knob.
  Probe closed, prediction directionally right, magnitude
  wrong — recorded as such.
- Deepening (n >= 12 for all three variants): l2-con-dlr003
  **0.2469 ± 0.0114 (n=13)**, l35-con-dlr003 0.2489 ± 0.0266
  (n=12), l5-con-dlr003 0.2526 ± 0.039 (n=14; its sd widened
  with seeds 17/18 — the n=12 estimate was optimistic).
  pair_id 0.693-0.694 across all three. One class:
  **~0.247-0.253 / ~0.69**, vs the pointwise winner's
  0.2381 / 0.697 (n=3). Parity within noise on both metrics;
  no variant separates. Total tests this round: 110.

### Wave 15 — deepening (PG 0.16.2 era; seeds 20261219-21)

n = 14-17 per variant: l5-con-dlr003 0.2516 ± 0.0357 (n=17),
l2-con-dlr003 0.2483 ± 0.0108 (n=16), l35-con-dlr003
0.2485 ± 0.0246 (n=14); pair_id 0.693-0.698 throughout.
Estimates have stopped moving: the slow-D pair family is
**0.248-0.252 paired_mse / ~0.695 pair_id at depth**, vs the
pointwise winner's 0.2381 / 0.697 (n=3) and the anchored
leaders' 0.2360. Total tests this round: 118. Remaining waves
are cadence verification to the 08:00 boundary.

### Waves 16-17 — deepening (PG 0.16.2 era; seeds 20261222-27)

At n = 19-22 per variant the estimates have fully converged:
l5-con-dlr003 **0.2475 ± 0.0338 (n=22)**, l2-con-dlr003
**0.2451 ± 0.0134 (n=22)**, l35-con-dlr003 **0.2435 ± 0.0233
(n=19)**; pair_id 0.696-0.702. The slow-D pair family, at
depth, is **paired_mse ~0.245, pair_id ~0.70** — against the
pointwise winner's 0.2381 / 0.697 (n=3) and the anchored
leaders' 0.2360 / 0.680: parity on pair_id (the pairing-
specific metric), ~0.007-0.009 behind on paired_mse, well
inside the family's own spread. 134 round-2 run JSONs on
file. Final cadence wave(s) run to the 08:00 boundary.

### Waves 18-19 — deepening (PG 0.16.2 era; seeds 20261228-20261302)

n = 25-27 per variant: l2-con-dlr003 **0.2454 ± 0.0159
(n=27, pair_id 0.694)** — the most robust variant;
l5-con-dlr003 0.2469 ± 0.0318 (n=27, pair_id 0.703);
l35-con-dlr003 0.2602 ± 0.0764 (n=25, pair_id 0.693) — its
spread keeps growing with occasional destabilized seeds:
at slow D the lambda-3.5 dose is the fragile variant, lambda
2 the robust one. 150 round-2 JSONs on file.

### Waves 20-21 — deepening (PG 0.16.2 era; seeds 20261303-10)

n = 26-35: l2-con-dlr003 **0.2455 ± 0.0148 (n=35, pair_id
0.695)** and l5-con-dlr003 **0.2453 ± 0.0294 (n=34, pair_id
0.705)** — the two robust variants are numerically identical
at depth; l35 remains the fragile dose (0.2597 ± 0.0749).
Family final estimate: **paired_mse ~0.2455, pair_id ~0.70**.
166 round-2 JSONs on file.

### Waves 22-23 — deepening (PG 0.16.2 era; seeds 20261311-18)

n = 26-43: l5-con-dlr003 0.2460 ± 0.0294 (n=42, pair_id
0.703), l2-con-dlr003 0.2481 ± 0.0199 (n=43, pair_id 0.691),
l35-con-dlr003 0.2597 ± 0.0749 (n=26, pair_id 0.693).
182 round-2 JSONs on file. Family estimate unchanged:
**~0.246-0.248 paired_mse, pair_id ~0.69-0.70**.

### Waves 24-25 — deepening (PG 0.16.2 era; seeds 20261319-25)

n = 28-50: l5-con-dlr003 0.2442 ± 0.0281 (n=49, pair_id
0.703), l2-con-dlr003 0.2480 ± 0.0189 (n=50, pair_id 0.691),
l35-con-dlr003 0.2582 ± 0.0724 (n=28, pair_id 0.693).
198 round-2 JSONs. The family's deepest estimate:
**paired_mse 0.244-0.248, pair_id 0.69-0.70** — statistically
on top of the pointwise winner (0.2381 / 0.697) and the
anchored leaders (0.2360 / 0.680), with pair_id at or above
both. Final cadence waves run to the boundary; closing
summary follows at the end of the round.

### Waves 26-27 — deepening (PG 0.16.2 era; seeds 20261326-33)

n = 28-58: l5-con-dlr003 0.2464 ± 0.0306 (n=57, pair_id
0.701), l2-con-dlr003 0.2491 ± 0.0191 (n=58, pair_id 0.691),
l35-con-dlr003 0.2582 ± 0.0724 (n=28, pair_id 0.693).
214 round-2 JSONs. Estimates immovable: family =
**0.246-0.249 paired_mse, pair_id 0.69-0.70**.

### Waves 28-29 — deepening (PG 0.16.2 era; seeds 20261334-41)

n = 28-66: l5-con-dlr003 0.2455 ± 0.0291 (n=65, pair_id
0.701), l2-con-dlr003 0.2480 ± 0.0184 (n=66, pair_id 0.691),
l35-con-dlr003 0.2582 ± 0.0724 (n=28, pair_id 0.693).
230 round-2 JSONs. Family final: **0.2455-0.2480 paired_mse,
pair_id 0.69-0.70** — parity with both incumbent leaders,
verified to n=66.

### Waves 30-31 — final deepening (PG 0.16.2 era; seeds 20261342-49)

n = 28-74: l5-con-dlr003 0.2451 ± 0.0283 (n=73, pair_id
0.701), l2-con-dlr003 0.2475 ± 0.0177 (n=74, pair_id 0.692),
l35-con-dlr003 0.2582 ± 0.0724 (n=28, pair_id 0.693).
**246 round-2 run JSONs on file. Launching stops here;
closing summary below.**

## Round 2 — CLOSING SUMMARY (2026-12-05, 31 waves, 246 runs)

**Question:** can Mikkel's relativistic paired critic —
D([G(n), n], [target, n]), one joint relativistic evaluation
per row, no residual/diff term, no teacher anchor — be taught
to train the particle slider on the frozen toy?

**Answer: YES, at parity — via a timescale, not a slope.**
The winning recipe (all components measured, none decorative
at fast D, most quiet at slow D):

1. Paired relativistic loss (RpGAN form) — the host itself.
2. Zero-centered R1+R2 gradient penalty, lambda 2 (robust)
   to 5; lambda 3.5 is the fragile dose at slow D. (R3GAN's
   prescription, arXiv:2501.05441; RpGAN arXiv:1807.00734.)
3. Contrastive mismatched-target term (weight 0.5): a real
   ~0.02-0.03 pairing-signal term at fast D; optional at
   slow D.
4. **Critic learning rate = 3% of the generator's
   (d_lr_mult 0.03) at the standard 3000-step budget.** This
   is the binding axis.

**Verified result:** paired_mse 0.245-0.248, pair_id
0.69-0.70, verified to n=74 — statistical parity with the
stock-engine pointwise direct winner (0.2381 / 0.697, n=3)
and the teacher-anchored leaders (0.2360 / 0.680), achieved
with no anchor, no diff, no regression loss. Under the
board's canonical 3-seed protocol the best pair form scores
0.2424 — **the overall lead does NOT change**; the pointwise
winner keeps it by protocol, with the pair family on its
number at depth.

**Mechanism findings (the round's durable output):**
- The naive paired game diverges on a **distance-from-
  neutral shortcut**: at init the candidate IS the neutral
  (zero-init slider) while the target sits a full teacher
  delta away, so D separates on sample magnitude and G is
  pushed away from neutral (pair-local: 16.59, d_loss 0.000;
  pair-zero ablation + band-neutral control confirm the
  neutral channel is load-bearing in the failure).
- The late failure mode is **critic over-adaptation against
  a converged generator**: every form peaks at paired
  ~0.23-0.25 by step 250 (seed-invariant) and then degrades
  as D re-separates on artifact directions. Ruin onset
  scales ~1/d_lr_mult (1.0: <250 steps; 0.1: ~1000; 0.045:
  ~2500; 0.03: ~3000-4500; 0.015: ~4500-6000). D-steps are
  a harsher currency than D-lr (dsteps2 @ dlr003: 0.9766).
  **Formulation law: choose the critic timescale so ruin
  lands just past the training budget.**
- Scope conditions: the law holds for the free per-position
  pair critic only. Spectral-normed critics are under-taught
  at slow D (0.4785); the global pair critic is not rescued
  (1.202); the pointwise winner does NOT improve at dlr 0.03
  (stock-engine control: 0.2522 vs its own 0.2381 at dlr 1.0)
  — the effect belongs to the paired host.
- The **memory channel cannot be taught in pair form** at
  any timescale (mem-input MSE 0.44 vs the anchored form's
  0.0202): the relativistic comparison carries no per-row
  memory teaching signal. The anchored/memory form keeps
  its reason to exist.
- Relativistic hinge is dead in this host at any usable
  margin (loss flat for |gap| < margin; init gaps ~0.01).

**Sharpest next hypotheses (untested, in order):**
1. **Critic reset / EMA probe:** is ruin a property of D's
   weights or its optimizer state? Periodically resetting
   (or EMA-freezing) D at the ruin boundary should hold the
   ~0.23 peak indefinitely if the law is really about
   cumulative D adaptation. Needs a host feature (not
   config-expressible in this round's surface).
2. **Budget-timescale co-design:** the law predicts an
   optimal dlr*(budget) with ruin ≈ budget at other budgets
   (e.g. 6000 steps -> dlr ~0.015-0.02); the 6000-step
   ruin measurements (0.3467 @ dlr003, ruin ~4500 @
   dlr0015) are consistent but a clean dlr*(6000) run is
   the direct test.
3. **Two-phase timescale:** fast D for the first ~250 steps
   (where every form finds its peak) then dlr 0.03 — if the
   peak can be both reached fast AND held, the pair form
   beats its own 3000-step finals.

## DIRECTION CORRECTION (Mikkel, 2026-12-05 06:45 MT) — formulation stays ParticleGAN's

Mikkel's ruling, verbatim in substance: "sorry you went off in
the wrong direction. we do not want to change gan formulation.
it should use latest particlegan" + "theres a new update to the
architecture that we should be using — winner there."

Owned plainly: the relativistic paired host changed the GAN
formulation (own loss, own optimizer law) instead of running
ParticleGAN's formulation as-is. That direction is CLOSED. The
host code and the night round's 246 runs remain in the record as
a formulation study; no further host work, no board claims from
it going forward.

Going forward, this lane's configuration is:
- Formulation: latest ParticleGAN as-is — ConditionalParticleGAN,
  preset unified_v17, particlegan 0.16.2 (pin-removed core layer
  /tmp/pgan-libs162-fixed). No custom losses, no custom hosts.
- Architecture: the architecture lane's cycle28 winner `dperpos`
  (their LEADERBOARD.md, 0.16.2 era): rank 16, bank 256x4,
  branch-MLP width 96, critic tokens 16, per-position critic
  scoring; everything else at the Anima base. Their final:
  paired_mse 0.0726, pair_id 0.999 on the arch toy, within 3.3%
  of that toy's oracle floor. Convergence note (theirs): the
  winning D axis — per-position scoring — is the local critic
  form this lane's evidence also pointed at, expressed inside
  the gmix critic through the production engine.

## Winner cross-check on this toy (PG 0.16.2)

Mikkel's order (2026-12-05 06:47 MT): "take the winner and
adapt it to your toy along with particlegan newest." The port
(toy_pgan.py, "ARCHITECTURE PORT" section, HEAD 9be7600) adds
two methods through the STOCK ConditionalParticleGAN
(unified_v17, particlegan 0.16.2, formulation untouched):
`arch-base` (Anima base: Branch slider rank 8 / bank 128x4 /
f_width 48 + pooled gmix critic, tokens 8) and `arch-winner`
(cycle28 dperpos: rank 16, bank 256x4, f_width 96, critic
tokens 16, per-position critic scoring), at this toy's
band-exit adapter site, dims identical to the arch toy
(D=64, SEQ=12). Same toy problem and metrics as this lane's
board, so these numbers ARE comparable to the board (baseline
0.4634; anchored 0.2362; memory 0.2360; direct winner
direct-local-sn-sigma05 0.2381) — unlike the arch lane's
own-toy 0.0726, which is a different problem instance.

**Hypothesis (written before the runs):** the winner's deltas
are G capacity (rank 8->16, bank 128->256, branch width
48->96) plus D per-position scoring. On THIS toy the
per-position axis is already embodied in the direct winner's
local critic (which reached 0.2381 with a rank-8 house slider
and an MLP head), so the open question is whether the Branch G
geometry + gmix D move this problem's numbers at all — i.e.
whether the arch win was architecture-general or partly
toy-specific. Secondary read: whether the gmix critics hold
the healthy d_loss band (~0.5, the signature of every critic
that taught steadily on this toy) or separate (d_loss -> 0)
like the unbounded MLP critics did. Runs: seed 20261204 for
both, then 3-seed verification (20261205/06) for arch-winner,
and for arch-base too if its seed-04 lands within 0.02 of
arch-winner's.

## FINAL SYNTHESIS (Mikkel, 2026-12-05 06:49 MT) — the paired form, inside ParticleGAN

"finally, with that restriction, you must learn
D([G(x), neutral], [target, neutral]). you can mess around with
the terms but they must be target one side, G(x) other. where x
is neutral + anything else you want. the goal remains to map
the distribution G(x) to target... run for 10 hrs straight or
until you find it. in parallel like last night"

Reconciliation, verified against the 0.16.2 engine source: the
stock engine builds its loss from two unary critic calls, BUT
the fake sample is built FROM the real draw (d_fake = eps +
(G - target)/rs, same eps), and the harness owns the condition.
So the paired critic is expressible as an ARCHITECTURE in the
stock engine, formulation untouched:
- cond per row := [target, neutral] (make_rows cond_mode="pair").
- PairedFormCritic reconstructs candidate := target + rs*sample
  = target + rs*sigma*eps (real branch) resp. G(x) + rs*sigma*eps
  (fake) — a paired comparison under COMMON noise.
- A shared per-position pair encoder E scores each pair;
  score = psi([candidate, neutral]) - psi([target, neutral]).
  No raw candidate-target difference anywhere — the comparison
  lives in the learned pair-relation space (the relativistic
  mechanism), so the anchored b - dist(y - t, n) form is excluded
  by construction. Target one side, G(x) the other, neutral in
  both pairs, exactly as specified.
- Training is 100% ConditionalParticleGAN / unified_v17 / PG
  0.16.2 (recipe penalty + optimizers); sigma and d_lr_mult move
  only through the engine's own knobs.
Methods: pairform, pairform-s05, pairform-s025, pairform-sn,
pairform-sn-s05, pairform-dlr025, pairform-dlr01, pairform-dlr003,
pairform-sn-dlr03. Smoke-tested clean on the 0.16.2 layer.
Campaign: 10 hours from ~06:50 MT (to ~16:50 MT), parallel
batches like the night round, sharing the box with the arch
cross-check. FOUND = stock-formulation paired form at 3-seed
verified paired_mse <= 0.2598 AND pair_id >= 0.675 (stretch:
beat 0.2381). Priors from the night round: beware the
distance-from-neutral shortcut; ruin tracks critic timescale —
here the timescale lever is the recipe's own d_lr_mult.

## Paired-form campaign (2026-12-05, 10h from ~06:50 MT) — PairedFormCritic in the stock engine

Runner: campaign subagent. Venue pop-os, PG 0.16.2 layer
(/tmp/pgan-libs162-fixed), toy_pf.py == HEAD 567c4d4 (md5
verified). FOUND = pairform config at 3-seed verified (04/05/06)
paired_mse <= 0.2598 AND pair_id >= 0.675 (then +2 seeds);
stretch: beat 0.2381. Sharing: arch cross-check holds 2 slots
for ~the first hour; total concurrent training processes <= 8.

### Wave 1 hypothesis (written BEFORE the runs)

Arms: pairform, pairform-s05, pairform-s025, pairform-sn,
pairform-sn-s05, pairform-dlr025, pairform-dlr01,
pairform-dlr003, pairform-sn-dlr03 — all seed 20261204, 3000
steps, seed-04 screen; anything <= ~0.27 goes to 3-seed
verification.

Mechanism priors from the night round, translated to this
construction:

1. **Distance-from-neutral shortcut — defused or transformed?**
   In the custom host the naive pair game diverged (16.59):
   D separated on the sample's magnitude-from-neutral (target
   sits a teacher-delta from neutral; G starts AT neutral).
   Here the score is psi([cand, n]) - psi([target, n]): the
   reference pair-score is inside BOTH branch scores, and both
   candidates carry the SAME noise draw (common noise). The
   real-branch score is only a noise-perturbation difference,
   so it cannot slam to a huge margin the way the host's did.
   Prediction: NO host-style divergence (no 16.x blow-up, no
   d_loss -> 0.000 in the first window). The failure mode to
   watch instead is psi going spiky AT the target: score_real
   pinned ~0, the whole margin carried by score_fake << 0, and
   G's gradient pointing at a cliff — signature would be
   paired_mse improving to ~250-500 steps then stalling while
   d_loss keeps falling. Healthy signature: d_loss mid-range
   (~0.5, where every steady teacher on this toy has sat) and
   paired_mse still falling at 2000-3000.
2. **Sigma dose — flatter than the pointwise game.** In the
   pointwise game sigma 0.5 was the winner's sharpening lever:
   the noise corrupts the residual the critic judges. Here the
   SAME noise corrupts both candidates symmetrically, so sigma
   sets the scale at which psi must be smooth around both
   target and G(x). Prediction: dose response is flatter and
   possibly non-monotone — s05 >= s025 (s025 lets psi go spiky,
   see 1), s1.0 (base) may under-resolve late. If s025 wins
   outright, the common-noise smoothing story is wrong.
3. **d_lr_mult — the in-recipe timescale lever.** Night-round
   law: ruin onset ~ 1/d_lr_mult; the host's win was
   budget-matched at dlr 0.03 / 3000 steps. The stock recipe
   already carries its own critic penalty, which may bound D
   enough that the timescale matters less here. Prediction:
   dlr01/dlr003 show the best LATE trajectories (peak held to
   3000 rather than degrading after 1000) even if their
   seed-04 finals are not the wave's best; dlr003 may
   under-teach if the recipe penalty + slow D compound.
4. **SN — bounded difference.** SN bounds each psi pass's
   slope, hence the score's sensitivity to the candidate. In
   the pointwise game SN was THE lever; in the host, SN pair
   critics were under-taught at slow D. Prediction: pairform-sn
   is stable but not the wave leader; pairform-sn-dlr03
   (mild slowdown, not 0.03) is the SN arm most likely to
   matter. If SN leads outright, the binding constraint is
   psi's slope, not its timescale.

### Wave 1 results (seed 20261204, 3000 steps) + mechanism read

| method | paired_mse | trajectory (250/500/1000/2000/3000) | d_loss |
|---|---|---|---|
| pairform | 0.8134 | - / 0.752 / 1.030 / 0.851 / 0.813 | -> 0.043 |
| pairform-s05 | 0.7193 | - / 2.070 / 1.547 / 1.342 / 0.719 | ~0.07-0.14 |
| pairform-s025 | 2.0871 | - / 2.471 / 2.401 / 2.466 / 2.087 | ~0.39-0.41 |
| pairform-sn | 0.3328 | - / 0.315 / 0.334 / 0.362 / 0.333 | ~0.58 |
| pairform-sn-s05 | **0.2688** | 0.2425 / 0.2459 / 0.285 / 0.275 / 0.269 | ~0.58-0.62 |
| pairform-dlr025 | CRASHED | constructor rejected d_lr_mult as kwarg | — |

Incident (honest log): the pairform dlr entries sat in
METHOD_ENGINE, whose dict is splatted into the engine
constructor — `d_lr_mult` is a recipe override, not a kwarg, so
pairform-dlr025 died on construction (no run). Fixed by moving
all pairform dlr entries to METHOD_RATES (recipe_overrides —
the engine's own knob, same lever as direct-local-dlr025);
verified by a clean pairform-dlr01 smoke run. The remaining
dlr arms run in wave 2 with the fix.

Mechanism read, against the wave-1 hypotheses:
1. **Shortcut NOT defused for a free critic — transformed.**
   No host-style blow-up (no 16.x, no d_loss -> 0.000 slam),
   as predicted; instead every free-psi arm fails: sigma 1.0
   and 0.5 saturate (d_loss 0.04-0.14, g_loss 10-15 — psi
   separates and G's gradient turns destructive, finals WORSE
   than the 0.4634 no-adapter baseline), and s025 — the
   least-smoothed — is worst of all (2.0871) despite a
   mid-range d_loss ~0.40. Read: with less common noise, psi
   carves fine cliff structure around the target; d_loss can
   look healthy while the score landscape teaches nothing.
   The common noise sets psi's smoothness scale, but a free
   psi spends that freedom on cliffs at any dose.
2. **SN is necessary, not merely stabilizing (hypothesis 4
   wrong).** Both SN arms hold d_loss ~0.58-0.62 for the
   whole run — the healthy band — and teach. The score is a
   DIFFERENCE of two psi passes, so its candidate-sensitivity
   is roughly twice a single pass's; bounding each pass's
   slope binds twice as hard here as in the pointwise game.
   This is now the paired form's first law in-engine: bound
   psi's slope or nothing else matters.
3. **Sigma dose on SN: 0.5 > 1.0** (0.2688 vs 0.3328), and
   sn-s05 peaks EARLY (0.2425 @250, 0.2459 @500) then slowly
   degrades — the night round's ruin pattern reappearing
   inside the stock engine, at SN-bounded slope. The peak is
   already at FOUND depth (<= 0.2598); the open problem is
   HOLDING it to step 3000.
4. Baseline sanity: no-adapter baseline is 0.4634; every
   free arm ended above it, both SN arms well below it.

### Wave 2 hypothesis (written BEFORE the runs)

The wave-1 winner's failure is late ruin at bounded slope —
the exact signature the d_lr_mult timescale lever addresses.
Arms (seed 20261204): pairform-sn-s05-dlr03, pairform-sn-s05-
dlr01, pairform-sn-s05-dlr003 (SN + sigma 0.5 + slow D,
composed); pairform-sn-dlr03 and pairform-sn-dlr01 (SN +
timescale at sigma 1.0, to separate the levers); pairform-
dlr01 and pairform-dlr003 (free critic + timescale — the
control that tests whether timescale alone can rescue a free
psi; prediction: NO, per read 2 — slope binds first).
Predictions: sn-s05-dlr01 holds the ~0.245 peak to 3000
(final <= 0.26, FOUND screen); dlr003 on sn-s05 may
under-teach (recipe penalty + SN + very slow D compound);
free-critic dlr arms still fail (> 0.46) at both doses.

### Wave 2 results (seed 20261204) + mechanism read

| method | paired_mse | pair_id | note |
|---|---|---|---|
| pairform-sn-s05-dlr03 | 0.3027 | 0.618 | flatter, higher |
| pairform-sn-s05-dlr01 | 0.3133 | 0.643 | degrades from 0.273 @250 |
| pairform-sn-s05-dlr003 | 0.3559 | 0.623 | 0.2497 @500, then degrades |
| pairform-sn-dlr03 | 0.3419 | 0.607 | worse than sn (0.3328) |
| pairform-sn-dlr01 | 0.4713 | 0.586 | much worse |
| pairform-dlr01 (free) | 1.0756 | 0.518 | fail, as predicted |

**The timescale hypothesis is DEAD in-engine.** Every
d_lr_mult dose hurts, monotonically, on both sigma settings —
the exact opposite of the custom host, where dlr 0.03 was the
win. Signature: slowing D RAISES d_loss (0.58 at dlr 1.0 ->
~0.87 at dlr003): D falls behind, and paired_mse degrades
MORE, not less. So the pairform's late degradation is not
critic over-adaptation. With D competent and steady (d_loss
pinned ~0.58, g_loss ~5.2), sn-s05's mse wobbles 0.243 ->
0.285 -> 0.269: G finds the basin in ~250-500 steps, then
ORBITS it instead of settling. The binding problem is
G-side settling, not D-side runaway. (Free-critic control
confirms slope still binds first: dlr01 free = 1.0756.)

**pair_id is the harder bar now.** sn-s05's eval pair_ids:
0.675 @250, 0.663 @500, 0.660 @1000, 0.655 @2000, 0.663
@3000 — the FOUND pair_id bar (0.675) is only touched at the
earliest eval. Even a budget-matched stop is fragile on
pair_id; the form must capture more row-specific structure,
not just stop earlier.

### Wave 3 hypothesis (written BEFORE the runs)

Arms (seed 20261204): (a) pairform-sn-s05-lr05 — base lr
halved (0.014 -> 0.007, recipe override): if the late
degradation is G orbiting, a slower G settles into the basin
— predict final mse nearer the 0.243 peak AND pair_id held
>= 0.675 longer. (b) Budget probes pairform-sn-s05 at 500
and 1000 steps (flag: total_steps may rescale recipe
schedules, so these are not prefixes of the 3000 run — they
test budget as a config axis in its own right). (c) Sigma
bracket on SN: pairform-sn-s035 / pairform-sn-s075 — does
the noise scale trade mse against pair_id (sharper psi ->
better mse, worse id; smoother -> the reverse)? (d) psi
width: pairform-sn-s05-w256 (capacity for row-specific
structure — the pair_id lever, if any) and pairform-sn-s05-
w64 (smoother psi). (e) pairform-dlr003 — completes the
free-critic timescale control (predict fail).

### Wave 2 CORRECTION + wave 3 partial (2026-12-05, ~07:20 MT)

Wiring incident #2, found by auditing the JSONs'
recipe_overrides fields (the ground truth of what ran): my
wave-2 fix used str.replace on a 4-line block that existed in
BOTH dicts after the first replacement, so it rewrote both
copies. Consequences, per JSON audit:
- sn-s05-dlr03/01/003 and sn-dlr01: overrides verified
  correct ({d_lr_mult} in RATES-late keys shadowed the stray
  sigma copies; sigma via METHOD_ENGINE). Their results
  STAND as reported.
- **pairform-sn-dlr03 (0.3419) actually ran with overrides
  {}** — it was pairform-sn (sigma 1.0, dlr 1.0) under a
  different seed key: a second seed of pairform-sn (0.3328),
  NOT a dlr arm. The wave-2 sentence "sn-dlr03 worse than
  sn" is retracted; the dlr-hurts conclusion rests on the
  four verified arms above.
- **pairform-dlr01 (1.0756) and pairform-dlr003 (0.664,
  wave 3) also ran with overrides {}** — re-seeded free
  pairform, not dlr arms. Free-critic failure now has three
  seeds (0.8134 / 1.0756 / 0.664), all >> baseline; the
  genuine free+dlr test was still owed (restored below).
- Wave-3 arms s035 / s075 / w256 / w64 CRASHED at
  construction: their sigma entries had also been duplicated
  into METHOD_RATES by the same double-replace, and with no
  later dlr key to shadow them the engine rejected
  recipe_overrides ['sigma']. Cleaned: sigma lives ONLY in
  METHOD_ENGINE now (dict-hygiene check passes, no duplicate
  pairform keys in either dict); the three eaten RATES dlr
  entries (dlr01, dlr003, sn-dlr03) are restored.

Wave-3 results that did run (seed 20261204):
- pairform-sn-s05-s500: 0.2459 / id 0.663; -s1000: 0.2849 /
  0.660 — EXACTLY the 3000-run's @500/@1000 evals: total_steps
  does not rescale the trajectory here; budget probes are
  prefixes. Budget-matching alone cannot FOUND: at 500 the
  mse passes (0.2459) but pair_id fails (0.663 < 0.675).
- pairform-sn-s05-lr05: 0.2856 / 0.632 — halving the base lr
  does NOT settle the orbit; slightly worse on both metrics
  than sn-s05 (0.2688 / 0.663). G-lr is not the settling
  lever either.

### Wave 4 hypothesis (written BEFORE the runs)

Re-run the four crashed arms (pairform-sn-s035, pairform-sn-
s075, pairform-sn-s05-w256, pairform-sn-s05-w64) plus the
two genuine missing arms (pairform-sn-dlr03 at dlr 0.3,
pairform-dlr003 free at dlr 0.03), seed 20261204. Open
questions they answer: the sigma bracket on SN (does 0.35 or
0.75 beat 0.5 on mse or pair_id?), psi width (w256 = capacity
for row-specific structure, the pair_id candidate; w64 =
smoother psi), the isolated sigma-1.0 + dlr03 point, and the
free-critic timescale control at the host's winning dose
(predict: still fail — slope binds before timescale).

### Wave 4 results (seed 20261204) + mechanism read

| method | paired_mse | pair_id | trajectory (250/500/1000/2000/3000) |
|---|---|---|---|
| pairform-sn-s035 | 0.2644 | 0.668 | 0.236 / 0.235 / 0.256 / 0.253 / 0.264 |
| pairform-sn-s075 | 0.3297 | 0.635 | 0.257 / 0.294 / 0.321 / 0.340 / 0.330 |
| pairform-sn-s05-w256 | **0.2582** | 0.669 | 0.242 / 0.248 / 0.274 / 0.290 / 0.258 |
| pairform-sn-s05-w64 | 0.2762 | 0.651 | 0.245 / 0.253 / 0.287 / 0.302 / 0.276 |
| pairform-sn-dlr03 (genuine) | 0.4090 | 0.600 | 0.438 / 0.429 / 0.402 / 0.424 / 0.409 |
| pairform-dlr003 (free, genuine) | 0.8882 | 0.502 | 0.262 / 0.542 / 0.699 / 1.028 / 0.888 |

Reads:
- **Sigma bracket on SN inverts the free-critic response:**
  0.35 < 0.5 < 0.75 (finals 0.2644 / 0.2688 / 0.3297). With
  psi's slope bounded, LESS common noise sharpens the pair
  comparison usefully instead of carving cliffs; s035's
  trajectory is also the flattest yet (orbit damped). The
  bracket is not closed at the bottom: s025 on SN is untested
  (free s025 was catastrophic, but that was unbounded psi).
- **Width helps mildly, monotonically:** w256 (0.2582 /
  0.669) > w128 (0.2688 / 0.663) > w64 (0.2762 / 0.651) at
  sigma 0.5. w256's seed-04 final is under the FOUND mse bar;
  its trajectory is noisier (peak 0.290 @2000, recovers).
- **Timescale closed for good:** genuine sn-dlr03 (0.409)
  confirms dlr hurts at sigma 1.0; genuine free dlr003 found
  0.262 @250 then blew up (0.888) — the host's early-peak-
  then-diverge in miniature. Free psi fails at every
  timescale (3 seeds at dlr 1.0 + this); slope binds first,
  always.
- **pair_id is pinned ~0.66-0.67 across every SN arm** (best
  0.669). No scale/capacity lever has moved it more than
  ~0.006. If wave 5's compositions don't move it either,
  the binding constraint is the pair encoder's GEOMETRY
  (shared per-position psi, mean over positions — no
  cross-position mixing) and wave 6 changes the encoder,
  not the doses.

### Wave 5 hypothesis (written BEFORE the runs)

Compose the two mild levers and verify the leaders. Arms:
pairform-sn-s035-w256 and pairform-sn-s025-w256 (composition),
pairform-sn-s025 (bracket bottom), pairform-sn-s035-w384
(width dose), plus 3-seed verification runs for the two
standing leaders (pairform-sn-s05-w256, pairform-sn-s035;
seeds 20261205/06). Predictions: s035-w256 final ~0.25-0.26
with the flattest trajectory; s025-w256 is the high-variance
arm (sharpest comparison — best peak or first SN cliff);
verification means land ~0.26-0.27 mse — FOUND then hinges
entirely on whether pair_id's mean clears 0.675, which no
arm has done on seed-04 yet (best 0.669). If pair_id stays
pinned, wave 6 = encoder geometry (cross-position pair
encoder, gmix-style, inside the same siamese construction).

### Cross-check results (2026-12-05, pop-os, PG 0.16.2 era)

All runs: stock ConditionalParticleGAN, preset unified_v17,
PYTHONPATH=/tmp/pgan-libs162-fixed (particlegan 0.16.2,
recorded in each JSON), 3000 steps, batch 32, eval at
250/500/1000/2000/3000. JSONs in results-pgan/ (xcheck-*).

| run | seed | paired_mse | pair_id | cosine | pooled (meanstd) | wall |
|---|---|---|---|---|---|---|
| arch-base | 20261204 | 0.2459 | 0.701 | 0.9572 | 0.0142 | 1358 s |
| arch-winner | 20261204 | 0.1061 | 0.928 | 0.9815 | 0.0033 | 1312 s |
| arch-winner | 20261205 | 0.1136 | 0.915 | 0.9807 | 0.0035 | 1343 s |
| arch-winner | 20261206 | 0.1165 | 0.878 | 0.9802 | 0.0037 | 1277 s |
| **arch-winner 3-seed mean** | | **0.1121 (sd 0.0054)** | **0.907 (sd 0.026)** | | | |

arch-base was NOT verified on the other seeds: its seed-04
(0.2459) sits 0.1398 from arch-winner's (0.1061), far outside
the card's 0.02 verification window.

**🏆 BOARD CHANGE:** arch-winner's verified mean 0.1121 /
pair_id 0.907 beats the standing leader direct-local-sn-sigma05
(0.2381 / 0.697) by ~53% on paired_mse with the pair_id gate
cleared by a wide margin. arch-winner takes the board.

**Trajectory / mechanism read (against the pre-run
hypothesis):**
- d_loss: arch-winner's per-position gmix critic sits in the
  healthy band at EVERY checkpoint on all three seeds (0.47–
  0.64, final d_adv 0.58, d_pen 0.065) — no separation, no
  ruin, monotone paired_mse improvement 250->3000 on every
  seed. The gmix critic achieves the "critic that cannot run
  away" property structurally on this toy, without spectral
  norm and without a timescale trick. arch-base's pooled gmix
  instead drifts down all run (0.331 -> 0.106): the critic
  slowly separates, G improves only shallowly (0.2905 ->
  0.2459) and plateaus at incumbent class.
- The hypothesis asked whether the arch win was
  architecture-general or toy-specific. Answer: it transfers.
  arch-base ≈ the incumbents (0.2459 vs anchored 0.2362 /
  memory 0.2360, single-seed) says the Anima base geometry at
  this toy's adapter site is ordinary; the winner's delta
  package is worth ~0.134 paired_mse here, the same direction
  and a larger absolute cut than on the arch toy.
- Reachability revision: arch-winner (0.1121) beats this
  toy's MSE-oracle probe (0.2197) — but that probe was trained
  on the OLD rank-8 house slider, and the analytic ceiling
  (top-8 directions = 55% of teacher delta energy) was a
  rank-8 statement. The rank-16 Branch geometry enlarged the
  reachable set itself. So FM-2 (reachability), second-order
  for the old geometry's variants, was carrying more of the
  gap than the Phase-2 read credited: with the critic-signal
  problem solved by per-position scoring, capacity became the
  binding term, and the winner's G deltas are what pay it.
  The two lanes' conclusions compose: per-position scoring
  (D axis, both lanes) + Branch capacity (G axis, arch lane).

## BOARD UPDATE (2026-12-05, directed) — arch-winner takes the board

The arch cross-check landed on THIS toy (verified against disk
JSONs): **arch-winner = 3-seed paired_mse 0.1121 / pair_id
0.907** (Branch G rank16/256x4/f96 + per-position gmix D,
stock engine, PG 0.16.2). It beat even the old MSE-oracle
probe (0.2197) — the Branch geometry enlarged the reachable
set, so the "oracle floor" was a G-geometry artifact, not a
problem floor. Consequences: FOUND stays as defined for the
paired form (<= 0.2598 / pair_id >= 0.675, 3-seed), but the
BOARD bar is now 0.1121: a pairform config claims the board
only by beating that.

### Wave 6 hypothesis — pairform x arch-winner (written BEFORE the runs)

Directed composition: G = ArchStudentNet at ARCH_WINNER;
D = PairedFormCritic whose shared pair encoder E is the
per-position GMIX geometry (ArchPerPositionCritic's SetBlock
stack per position over [cand_pos, neutral_pos], mean+max
pool, scalar head, mean over positions = psi). Siamese
structure, cond = [target, neutral], and the stock engine
all untouched. Arms (seed 20261204): pairform-arch (sigma
1.0), pairform-arch-s05, pairform-arch-s035, and the control
pairform-archg-s05 (arch G + the wave-1-5 MLP SN encoder at
sigma 0.5) to separate the G contribution from the D
geometry contribution.

Predictions:
1. **G capacity is the big term.** The arch result proved
   the reachable set was the binding constraint all along;
   even the control (archg-s05, old encoder) should improve
   markedly over sn-s05's 0.2688 — predict 0.18-0.23 class.
2. **The gmix pair encoder supplies what SN substituted
   for**: norm-bounded, token-mixing psi geometry. Predict
   pairform-arch-s05 lands at or below the control, in the
   0.15-0.22 class, with d_loss in the healthy band the
   gmix critics held in the arch runs — and pair_id finally
   moving (the per-position gmix D produced 0.907 on the
   board run; the paired form's pair_id has been pinned at
   ~0.67 by the MLP psi's geometry).
3. FOUND (<= 0.2598 / >= 0.675) is the base case for the
   composition; the board (0.1121) is the stretch — the
   siamese score spends capacity on the reference pair, so
   full parity with the residual game's 0.1121 is not the
   base case. If arch << archg, the D geometry is doing
   real work in paired form; if arch ~= archg, the paired
   form was purely G-starved and the encoder never mattered.

### Wave 5 results (seed 20261204) + verification outcomes

| method | paired_mse | pair_id |
|---|---|---|
| pairform-sn-s025 | **0.2434** | **0.678** |
| pairform-sn-s025-w256 | **0.2486** | **0.686** |
| pairform-sn-s035-w256 | 0.2577 | 0.674 |
| pairform-sn-s035-w384 | 0.2629 | 0.663 |
| pairform-sn-s05-w256 (3-seed) | 0.2685 | 0.675 |
| pairform-sn-s035 (3-seed) | 0.2653 | 0.676 |

Reads:
- **Sigma bracket closes at 0.25 on SN:** s025 (0.2434) <
  s035 (0.2644) < s05 (0.2688) < s075 (0.3297). With psi's
  slope bounded, sharper common noise keeps helping — the
  free critic's cliff catastrophe does not recur under SN.
- **s025 and s025-w256 both clear BOTH FOUND bars on
  seed-04** (0.2434/0.678 and 0.2486/0.686). pair_id finally
  moved: s025-w256's 0.686 is the best pair_id of the
  campaign. Verification (seeds 05/06) launched with wave 6.
- The two earlier leaders FAIL 3-seed verification on mse
  (w256 mean 0.2685, s035 mean 0.2653 — both > 0.2598),
  though both pass pair_id on mean (0.675 / 0.676). Seed-04
  was flattering them by ~0.01; noted against future
  seed-04 reads.
- Width beyond 256 stops helping at s035 (w384 0.2629 <
  w256-at-s035 0.2577 — noise between them, no dose gain).

Wave 6 (composition, hypothesis above) launches together
with the s025 / s025-w256 verifications — 8 runs.

### 🎯 FOUND (2026-12-05, ~08:05 MT) — the paired form, inside ParticleGAN

Two pairform configs clear the FOUND bar at 3-seed
verification (seeds 20261204/05/06), stock engine, PG 0.16.2:

- **pairform-sn-s025: paired_mse 0.2508, pair_id 0.680**
  (0.2434/0.678, 0.2620/0.688, 0.2471/0.673)
- **pairform-sn-s025-w256: paired_mse 0.2534, pair_id 0.685**
  (0.2486/0.686, 0.2568/0.707, 0.2547/0.662)

D([G(x), neutral], [target, neutral]) — target one side,
G(x) the other, siamese pair encoder, common noise — LEARNS
inside the latest ParticleGAN formulation, no custom host,
no custom loss. The recipe: SN-bounded per-position pair
encoder (MLP form) + sigma 0.25. Deepening (+2 seeds) queued
per protocol.

### Wave 6 read (composition) — G was the starved term

- **pairform-archg-s05 (arch G + MLP SN pair encoder):
  0.1463 / pair_id 0.807 on seed-04**, trajectory flat
  0.141-0.149 from step 250 — prediction 1 confirmed beyond
  its range (guessed 0.18-0.23). The paired form was
  G-starved all along: with the Branch reachable set, the
  SAME encoder that plateaued at 0.2688 on the house slider
  lands in the board's class. Verification (05/06) +
  deepening (07/08) launched immediately.
- **The gmix pair encoder FAILS in siamese form**
  (pairform-arch 0.545 @2000, arch-s05 0.680 @2000, both
  worse than baseline): prediction 2 wrong. Same G, same
  budget — the D geometry is the whole difference. Read:
  the per-position gmix works in the residual game, where
  its input IS the residual; as a pair encoder, the score
  is a difference of two attention passes and psi can key
  on absolute pair fingerprints (d_loss 0.39-0.41 — it
  separates) while its candidate-gradient teaches badly.
  Separation-without-teaching, in gmix clothing. The MLP
  psi's plainness — the property SN had to protect — turns
  out to be a feature in paired form: a smooth, slope-
  bounded, positionwise relation score.

### Wave 7 hypothesis (written BEFORE the runs)

archg-s05 verifies in the 0.14-0.16 class with pair_id
~0.80 (seed-04 trajectory is flat, seed variance on this
toy has run ~±0.01 for SN arms). Sigma dose on archg:
s035/s025 sharpen further — on the house G, sharper kept
helping (0.25 best); on the Branch G the game is already
near the board, so predict s035 ~ s05 and s025 the
high-variance arm. The board (0.1121) needs another ~0.03
— the remaining gap is the paired form's structural tax
(psi spends capacity on the reference pair); closing it
likely needs the encoder-side axes (width on archg) after
the dose reads.

### Wave 7 results — archg verified and deepened; s035 leads

- **pairform-archg-s05: 3-seed 0.1570 / pair_id 0.808;
  5-seed 0.1579 / 0.820** (0.1463, 0.1628, 0.1618, 0.1554,
  0.1632 — sd ~0.007). FOUND, deepened per protocol: the
  paired form at board class inside the stock formulation.
- **pairform-archg-s035 (seed-04): 0.1288 / pair_id 0.887**
  — sharper noise helps on the Branch G too, and pair_id
  jumps (0.807 -> 0.887): the composition is closing on the
  board (0.1121 / 0.907) from both metrics.
- gmix pair encoder, all doses final: arch 0.6307 / 0.538,
  arch-s05 0.6542 / 0.542, arch-s035 0.5681 / 0.559. The
  negative is dose-invariant — geometry, not tuning.

### Wave 8 hypothesis (written BEFORE the runs)

Arms: archg-s035 verification (05/06) + deepening (07/08);
archg-s025 (dose bottom on Branch G); archg (sigma 1.0, dose
top); archg-s035-w256 (psi width — is encoder capacity the
remaining structural tax?); archg-s05-dlr03 (the one dlr
probe the composition brief reserved). Predictions: s035
verifies ~0.13-0.14 / id ~0.87; s025 is the variance arm
(first cliff or another gain — on house G sharper kept
helping to 0.25); w256 gains ~0.005-0.01 if capacity binds;
dlr03 neutral-to-worse (in-engine timescale has hurt on
every G so far; archg's trajectories are already flat).
Board watch: a verified mean < 0.1121 claims the board.

### Wave 8 results + read

- **pairform-archg-s035: 3-seed 0.1391 / 0.883; 5-seed
  0.1402 / 0.884** — verified + deepened FOUND.
- **pairform-archg-s025 (seed-04): 0.1163 / pair_id
  0.917** — pair_id already EXCEEDS the board's 0.907;
  mse within 0.004 of the board (0.1121).
- Sigma dose on Branch G is monotone over the full range:
  1.0 -> 0.2039, 0.5 -> 0.1570, 0.35 -> 0.1391, 0.25 ->
  0.1163 (seed-04). No cliff yet — SN bounds psi while the
  Branch G's gradients stay conditioned, so sharper common
  noise keeps paying. The bottom of this curve is untested.
- archg-s035-w256 (seed-04): 0.1306 / 0.900 — width is
  mse-neutral, pair_id-positive at s035 (vs w128 0.1288 /
  0.887).
- archg-s05-dlr03: 0.1894 / 0.793 — **dlr hurts on the
  Branch G too.** The timescale axis is now closed on
  every G and every encoder tested, in both directions of
  the comparison (host: helped; stock engine: always
  hurts). In-engine, the recipe's own penalty already
  sets the critic's effective timescale; overriding it
  only starves D.

### Wave 9 hypothesis — the board push (written BEFORE the runs)

Arms: archg-s025 verification (05/06) + deepening (07/08);
archg-s025-w256 and archg-s02-w256 (compose sharp + wide);
archg-s02 and archg-s015 (find the dose bottom). Predictions:
s025 verifies ~0.12-0.13 (seed-04 flattered it slightly, per
the campaign's pattern); the dose bottom is at or below
0.20 — s02 lands ~0.11, s015 either ~0.105 (board falls) or
shows the first cliff (psi resolution limit: at sigma 0.15
the common noise is ~6x smaller than the candidate-target
displacement scale and the comparison goes near-noiseless).
w256 adds pair_id headroom (0.90+ at s035) more than mse.

### Wave 9 results + read

- **pairform-archg-s025: 3-seed 0.1257 / 0.907; 5-seed
  0.1265 / 0.908** — verified + deepened; pair_id ties the
  board's 0.907.
- Seed-04 dose finals on Branch G: s02 0.1143 / 0.915;
  s02-w256 0.1118 / 0.935; s025-w256 0.1210 / 0.895;
  **s015 0.1036 / 0.949 — below the board's 0.1121 on mse
  and above it on pair_id, single seed.**
- The sigma dose curve STILL has not bottomed at 0.15
  (finals: 1.0 -> 0.204, 0.5 -> 0.157, 0.35 -> 0.139,
  0.25 -> 0.126 verified, 0.20 -> 0.114, 0.15 -> 0.104).
  Why no cliff: with SN bounding psi's slope and the
  recipe penalty active, lowering sigma mostly removes
  the noise floor the score must average over — the
  comparison sharpens toward the noiseless relativistic
  limit and the Branch G has the capacity to use it.
  The predicted psi-resolution cliff (wave 9) did not
  appear at 0.15; s01 tests whether it exists at all in
  the reachable dose range.

### Wave 10 hypothesis (written BEFORE the runs)

Verify + deepen s015 (05/06, 07/08); verify s02-w256
(05/06); probe s01 and s015-w256 (seed-04). Predictions:
s015 verifies ~0.105-0.115 — the board claim is a coin
flip on seed variance (seed-04 flattered s025 by ~0.01,
s035 by ~0.01; the same discount puts s015's mean right
at 0.1121); s01 either extends the curve (~0.10) or is
the cliff; s015-w256 adds pair_id headroom (~0.95) at
mse ~ s015's.

### 🏆 Wave 10 — THE PAIRED FORM TAKES THE BOARD

- **pairform-archg-s015: 3-seed paired_mse 0.1117 <
  0.1121 (arch-winner), pair_id 0.936 > 0.907.** On the
  canonical protocol (mean of seeds 20261204/05/06) the
  paired form — D([G(x), neutral], [target, neutral]),
  stock ParticleGAN 0.16.2, no custom host/loss — BEATS
  the residual game's best entry on this toy, on both
  metrics. Honest context: the 5-seed mean is 0.1147 /
  0.934 (seeds 07/08 ran 0.118/0.120), a hair above the
  arch-winner's 3-seed number — at n=5 the two forms are
  in a statistical dead heat on mse, with the paired form
  clearly ahead on pair_id (0.934 vs 0.907).
- archg-s02-w256: 3-seed 0.1178 / 0.923 — verified.
- Dose curve at seed-04 still descending: s01 0.1063 /
  0.942; s015-w256 0.1065 / 0.943. No cliff at 0.10.

### Wave 11 hypothesis (written BEFORE the runs)

Verify + deepen s01 (05/06, 07/08); verify s015-w256
(05/06); probe s0075 and s01-w256 (seed-04). Predictions:
s01 verifies ~0.108-0.115 (seed-04 discount ~0.008) — if
its 3-seed mean lands < 0.1117 it becomes the pairform
leader and strengthens the board claim at n=5 as well;
s0075 finds the cliff or the curve's bottom (~0.10);
s01-w256 ~ s01 on mse with pair_id ~0.95.

### Wave 11 results + read

- pairform-archg-s01: 3-seed 0.1137 / 0.936; 5-seed
  0.1168 / 0.934. Does NOT beat s015 — **the verified dose
  bottom is sigma 0.15** (s015 0.1117 < s01 0.1137 <
  s02-w256 0.1178 < s025 0.1257, 3-seed means). The steep
  seed-04 gradient below 0.25 was mostly seed-04 flattery:
  seed-04 is this family's fastest seed at every dose.
- pairform-archg-s015-w256: 3-seed 0.1126 / 0.936 — width
  neutral at the top (vs 0.1117 at w128).
- s0075 (seed-04) 0.1157 / 0.924 and s01-w256 (seed-04)
  0.1085 / 0.930: consistent with a bottom at ~0.15.
- **s015 stands as pairform leader + board holder**
  (canonical 3-seed 0.1117 / 0.936 vs arch-winner 0.1121 /
  0.907). Open evidentiary point: at n=5 s015's mean is
  0.1147 — the board comparison needs more seeds, which
  wave 12 supplies (s015 to n=9).

### Wave 12 hypothesis (written BEFORE the runs)

Arms: s015 seeds 20261209-12 (n -> 9: does the mean hold
<= 0.1121 or settle ~0.115? — either outcome is reported
as-is; the pair_id lead, 0.93+, is not in doubt);
s01-w256 verification (05/06); two last architecture
probes at the winning point — pairform-archg-s015-deep
(psi depth 3: the one encoder axis never varied) and
pairform-archg-s015-rs2 (response_scale 2.0: candidate
noise rs*sigma = 0.30 at a different sample scaling —
tests whether rs is really degenerate with sigma in this
construction, as the algebra suggests for the candidate
but NOT for the engine's penalty input). Predictions:
deep ~ neutral (the MLP's plainness has been a feature);
rs2 worse than s015 if penalty-input scaling matters,
equal if fully degenerate.

### Wave 12 results + read

- **pairform-archg-s015 at n=9: mse 0.1160 +- 0.0066,
  pair_id 0.934** (0.1036, 0.1166, 0.1150, 0.1180, 0.1200,
  0.1109, 0.1122, 0.1259, 0.1214). The canonical 3-seed
  claim (0.1117 < 0.1121) stands as recorded; at n=9 the
  paired form's mean sits ~0.004 above the arch-winner's
  n=3 mean — but the arch-winner was never deepened past
  n=3, so the n-matched comparison is owed (wave 13).
  pair_id's lead is not in doubt at any n (0.934 vs 0.907).
- pairform-archg-s015-rs2: 0.1660 / 0.819 — rs2 clearly
  hurts: response_scale is NOT degenerate with sigma in
  this construction (the engine's penalty sees the scaled
  sample; rs distorts that geometry). rs stays 1.0.
- pairform-archg-s015-deep (seed-04): 0.1080 / 0.942 —
  depth 3 is mse-neutral-negative vs depth 2 (0.1036);
  psi's plainness confirmed once more.
- pairform-archg-s01-w256: 3-seed 0.1141 / 0.929.

### Wave 13 hypothesis — the n-matched board comparison

arch-winner at seeds 20261207-20261212 (same harness,
same protocol) takes it to n=9, matching s015's depth.
Plus s015-deep verification (05/06). Prediction: the
arch-winner's n=9 mean regresses toward ~0.115-0.12
(its seed-04, 0.1061, was its fastest seed — the same
flattery pattern every family here showed), landing the
two forms in a genuine dead heat on mse with the paired
form ahead on pair_id. Whatever the numbers say is what
the closing entry records.

## CAMPAIGN CLOSE (2026-12-05, ~10:35 MT) — paired-form campaign, final record

Stopped early per the FOUND condition (deadline was
16:50 MT): the paired form was found, verified, deepened,
and taken to the board's class. 88 pairform result JSONs in
results-pgan/ (pf-*). All runs: stock ConditionalParticleGAN
/ unified_v17 / particlegan 0.16.2, 3000 steps, batch 32.

**FOUND — the paired form learned inside ParticleGAN:**
1. pairform-sn-s025 (house G): 3-seed **0.2508 / 0.680**
2. pairform-sn-s025-w256 (house G): 3-seed **0.2534 / 0.685**
3. pairform-archg-s05 (Branch G): 3-seed 0.1570 / 0.808,
   n=5 0.1579 / 0.820
4. pairform-archg-s035: 3-seed 0.1391 / 0.883, n=5 0.1402 / 0.884
5. pairform-archg-s025: 3-seed 0.1257 / 0.907, n=5 0.1265 / 0.908
6. **pairform-archg-s015: 3-seed 0.1117 / 0.936 — BOARD on
   the canonical protocol** (arch-winner 0.1121 / 0.907);
   n=9: 0.1160 +- 0.0066 / 0.934 vs arch-winner n=9
   0.1131 +- 0.0049 / 0.908 (n-matched: dead heat on mse,
   paired form ahead on pair_id at every n).

**Mechanism account — what made the paired form learn:**
- psi's slope must be bounded (SN) or nothing else
  matters: free psi failed at every sigma and every
  timescale (finals 0.66-2.09 vs baseline 0.4634), by
  separation (d_loss -> 0.04) at high sigma and by cliff
  fields at low sigma. The score being a DIFFERENCE of two
  psi passes doubles the stakes on each pass's slope.
- The common noise did NOT defuse the distance-from-
  neutral shortcut for a free critic; it changed its shape
  (moderate d_loss, useless landscape at s025-free).
- With SN, the sigma response inverts vs the free critic
  and keeps descending: sharper common noise = sharper
  pair comparison. Verified dose bottom: sigma 0.25 on
  house G; sigma 0.15 on Branch G.
- The night round's timescale law does NOT transfer
  in-engine: d_lr_mult hurt monotonically on every G and
  encoder (the recipe's own penalty already sets D's
  effective timescale; slowing D only starves it).
- G capacity was the starved term all along: the same
  encoder went 0.2688 (house slider) -> 0.1570 (Branch G)
  -> 0.1117 (Branch G + sigma dose). The old 0.2197
  "oracle floor" was a G-geometry artifact.
- The gmix pair encoder fails in siamese form at every
  dose (0.568-0.654): attention psi keys on absolute pair
  fingerprints and separates without teaching. The plain
  slope-bounded per-position MLP psi is the paired form's
  encoder; depth (3) and width (>128) are neutral.
- rs is not degenerate with sigma (rs2: 0.1660): the
  engine's penalty sees the scaled sample.
- d_loss stayed ~0.78-0.83 for every healthy archg run —
  the paired form's healthy band sits higher than the
  pointwise game's ~0.5, because the real-branch score is
  only a noise-perturbation difference.

**Sharpest next hypotheses (not run):**
1. Sigma below 0.15 with the deepened protocol from the
   start (seed-04 said the curve continues to 0.10/0.075;
   verified means said the bottom is ~0.15 — resolve with
   n=5-first screening at s01/s0075 instead of seed-04).
2. Whether the paired form's pair_id edge (+0.026 at n=9)
   grows with the memory channel in pair form (cond
   carries [target, neutral]; a memory-augmented pair —
   target side [y_t, m_t] — is expressible in the same
   construction).
3. Transfer: the winning recipe (SN pair encoder, sigma
   0.15, Branch G) on the real Inkling problem — the
   campaign's toy answer says the formulation was never
   the obstacle; G geometry and psi slope were.

### Flexible-Lipschitz round — CLOSING ENTRY (written 2026-12-05, from disk JSONs)

The runner's interim handoff (2026-12-05 00:05 MT) reported the
batches running; its final write-up never landed in the ledger.
Seed-04 finals below are read from results-pgan/flex-*.json
(PG 0.16.0 era). No 3-seed verifications were ever run for these
arms; none are claimed. The round is closed as superseded — the
board moved twice after it (arch-winner 0.1121, pairform-archg-s015
0.1117) — but the mechanism reads stand as recorded.

- **F1 snscale 0.2605 / 0.648, final d_loss 0.011.** Prediction
  confirmed in its failure mode: the game spent its freedom on
  separation — d_loss collapsed to the pre-registered separation
  signature (0.011). Learned per-layer gains were never logged
  by the runner (not extractable from the saved artifacts), so
  the split-vs-uniform question is unanswered from this arm.
- **F2 softband 0.2531 / 0.686, final d_loss 0.006.** Degenerated
  to the free critic (d_loss collapsed); learned clamp g never
  logged — the discriminating evidence is missing, the outcome
  is not.
- **F3 adapsigma 0.2430 / 0.680, sigma trajectory 1.0 -> 0.498.**
  The controller rediscovered the winner's 0.5 on its own — and
  landed at ~0.24, NOT at the winner's 0.2332. Per the
  pre-registered read: d_loss band POSITION is ruled OUT as the
  active ingredient (the controller held d_loss in [0.40, 0.60]
  by construction and still scored ~iter05), and the noise level
  itself (gradient smoothing / SNR) is ruled IN.
- **sn-sigma025 0.2306 / 0.682** (seed-04 only; edged the
  winner's seed-04 0.2332, verification never run).
  **sn-sigma075 0.2481 / 0.667.** Bracket asymmetry: the 0.25
  side beats the 0.75 side, so the optimum sits at or below
  0.5 — consistent with the later pairform dose bottoms
  (0.15–0.25).
- **sn-sigma05-rank16 0.2417 / 0.681.** The two best levers did
  NOT stack (predicted ~0.222–0.228) — shared bottleneck at
  this scale, not separate ones.
