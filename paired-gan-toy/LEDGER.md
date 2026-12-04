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

## Phase 2 — hill-climbing iterations (strictly sequential, ONE change each)

Standing best at campaign start: direct game, paired_mse 0.4404.
Target: ≤ 0.2466 with pair_id ≥ 0.769 (3-seed mean) — see PROBLEM.md.

Iteration log (hypothesis · change · result · verdict · next):

*(iterations begin with the first cron run after founding)*
