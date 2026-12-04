# Paired-GAN Toy — Leaderboard (seeded 2026-12-04, FROZEN baseline for Phase 2)

All entries measured with `toy.py --all --steps 500` on pop-os
(RTX A6000, torch 2.14.1+cu130, inkling-venv), seed 20261204, frozen
held-out set (128 sequences). Raw JSON in `results/`. Wall time per
training entry: 3.5–6.2 s. **Primary metric: paired_mse (lower wins).**
Pooled numbers are diagnostics only.

| # | entry | paired_mse | ratio vs baseline | pair_id_acc (hard) | paired_cos | pooled_dist (diag) | critic_acc (diag) | grad_align (diag) |
|---|---|---|---|---|---|---|---|---|
| — | **memory-augmented anchored (incumbent, real project's best)** | **0.2325** | 0.492 | **0.794** | 0.960 | 0.0204 | 0.50* | 0.753 |
| — | **teacher-anchored critic (incumbent to beat)** | **0.2349** | 0.497 | 0.769 | 0.959 | 0.0227 | 1.00* | 0.753 |
| 1 | direct adversarial game (the hill's starting point) | 0.4404 | 0.932 | 0.639 | 0.924 | 0.1340 | 0.992 | 0.379 |
| 2 | no-adapter baseline (T=1) | 0.4723 | 1.000 | 0.626 | 0.920 | 0.1990 | — | — |
| ✗ | swap diagnostic (another input's teacher response) | 2.7088 | 5.735 | — | — | **0.0000** | — | — |

\* Anchored scores are hinge-trained scores, not calibrated classifier
logits; the sign-based "accuracy" is reported for completeness and is
not comparable across formulations. The direct critic's 0.992 *is* a
real classifier accuracy — and that is the point (below).

**Ceiling references (diagnostic only, ineligible as methods):**
- Oracle probe (same slider, regression-trained, 500 steps):
  paired_mse **0.2240**, ratio 0.474, pair_id 0.772. Even direct
  regression cannot reach 0 — the reachable floor is ≈0.22.
- Analytic: the teacher band delta's top-8 singular directions hold
  **55.0%** of its energy; the slider's output lives in an 8-dim
  subspace of the 64-dim band space.

**Memory channel (memory entry only):** predicted pass-2 memory
paired MSE **0.0126** vs the neutral-as-memory baseline 0.1101 — the
memory head really learns the pass-2 state (−89%), and the band score
improves pair_id (0.769 → 0.794) at equal paired_mse.

## The three phenomena, verified in these numbers

1. **Pooled-vs-paired trap:** the swap candidate has pooled distance
   exactly 0.0000 (it *is* teacher responses, permuted) and paired_mse
   2.7088 — 5.7× worse than doing nothing. A pooled-primary leaderboard
   would crown it #1.
2. **D separates, gradient is (mostly) useless:** the direct critic
   hits 99.2% held-out accuracy while the generator's gradient
   alignment with the paired direction is 0.379 (anchored: 0.753) and
   paired_mse improves only 0.472 → 0.440 (−7%). Its training
   trajectory oscillates (train paired_mse 0.48 → 1.29 → 0.56 → 0.86 →
   0.43 across 500 steps); the anchored trajectory is monotone-ish
   (0.48 → 0.23 → 0.24 → 0.24 → 0.23 → 0.22).
3. **Reachability ceiling:** oracle floor 0.2240 and top-8 energy
   55.0% — the anchored incumbents already sit within ~5% of the
   regression floor. The hill is therefore *not* "get to zero"; it is
   "close the direct game's 0.440 → ≤0.247 gap inside a reachable
   band whose floor is 0.224".

## The bar (from PROBLEM.md, now with numbers)

A direct-game formulation cracks it at: **paired_mse ≤ 0.2466**
(1.05 × anchored 0.2349) **and pair_id ≥ 0.769**, mean of 3 seeds,
no teacher state as a critic input, no regression term in training.
