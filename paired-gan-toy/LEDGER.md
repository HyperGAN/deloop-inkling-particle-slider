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
