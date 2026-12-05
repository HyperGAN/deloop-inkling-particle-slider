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
