# Paired-GAN Toy — Problem Statement (FROZEN 2026-12-04; amended same day, see Amendment)

## Amendment (Mikkel, direct, 2026-12-04 11:54 MT) — supersedes where it conflicts

1. **ParticleGAN only.** All training runs through the production core:
   `ConditionalParticleGAN`, ParticleGAN 0.12.0 / particle-sliders-core
   0.15.3. The v1 seeded entries were trained by a hand-rolled loop and
   are therefore **ineligible — diagnostics only**. The leaderboard was
   re-seeded through the core (`toy_pgan.py`).
   **Correction (Mikkel, 2026-12-04 11:56 MT):** the preset is NOT
   EMPF. The campaign uses the **released base formulation of the
   latest ParticleGAN: particlegan 0.16.0 + core 0.16.0, preset
   `unified_v17` (the package DEFAULT_RECIPE), as-is** — tuning around
   it is allowed, substituting it is not. All EMPF-measured entries
   are superseded pending re-measurement under unified_v17 (install
   of core 0.16.0 pending Mikkel's go — see LEDGER).
2. **Toy v2 contract change (forced by the core, logged in LEDGER):**
   rows are whole input sequences (the core calls `generated()` per
   row; per-position rows made a step ~0.85 s of pure overhead), the
   condition is the full per-position context flattened, and the coda
   is position-local so a sequence response is exact. Backbone seed,
   band, slider geometry, data and metrics are unchanged in kind; all
   seeded numbers were re-measured.
3. **Convergence budgets.** Every entry records its training length;
   an entry counts only at a budget where its paired_mse has plateaued
   (see LEADERBOARD convergence table).
4. **Leader marking.** The leaderboard names its current leader at all
   times; a change of leader is reported to the main chat when it
   happens, in addition to the milestone reports.
5. **Candidate PRs.** Serious candidate formulations from the
   literature/code sweep land as PRs against the campaign branch.

The success bar's *form* is unchanged (direct ≤ 1.05 × anchored
paired_mse, pair_id ≥ anchored, 3-seed mean, no teacher leakage, no
regression training); its absolute numbers are the re-seeded
ParticleGAN ones in LEADERBOARD.md.

**Campaign:** make the *direct* adversarial game match or beat the
teacher-anchored critic on the paired metric — or characterize precisely,
with measurements, why it cannot on this toy.
**Home:** `paired-gan-toy/` in HyperGAN/deloop-inkling-particle-slider.
Ledger + leaderboard live here (`LEDGER.md`, `LEADERBOARD.md`).
**Status:** FROZEN. Changes to this statement require a ledger entry
naming the change and Mikkel's go if it moves the bar.

## The problem (Mikkel's statement, condensed)

Given a pretrained network and a reference response for each input, can
a GAN train a small, shared adapter to bring the network's responses
toward their paired targets? Backbone frozen; the same adapter must
account for differences across inputs and generalize to new ones. The
goal is matching response distributions **conditional on the input** —
two inputs swapping responses leaves the pooled distribution unchanged
while breaking both pairs. A deterministic teacher is the special case
where each input's target distribution is a single response.

Direct game (the formulation that SHOULD work):

```
neutral   = frozen_network(input)
target    = reference(input)
candidate = frozen_network_with_adapter(input)
context   = context_from(input, neutral)
real_score = D(target,    context)
fake_score = D(candidate, context)
```

Known tension: (1) D can separate the observed responses while its
gradient does little to improve the match *within* a pair; (2) the
adapter can only reach responses its parameterization allows through
the frozen network.

## Toy instantiation (toy.py, seed 20261204 — everything below is fixed)

- **Backbone (frozen):** token embedding (vocab 48, width 64) + positional
  embedding → loop band of 2 blocks (4-head self-attention + MLP,
  residuals, LayerNorm) → coda of 1 identical block. All weights random
  at the frozen seed, `requires_grad=False` everywhere.
- **Teacher:** band looped **T=3** (shared weights, Inkling-style).
  Reference response `y_t = coda(band_T3 exit)`. Pass-2 memory
  `m_t = band state after pass 2`.
- **Student:** band at **T=1**; neutral `n = band_T1 exit`.
  Candidate band state `g = n + slider(ctrl)`, response
  `y_g = coda(g)` — generator gradient flows through the frozen coda
  to the adapter, as in the real network.
- **Adapter class (the only trainable student part):** the house
  particle slider — shared bank 128×4, down 64→8, router 8→128
  (softmax), mix 4→8, up 8→64 zero-initialised, scale alpha/rank = 1.
  2,592 parameters (direct/anchored). The memory variant adds a memory
  head (below). Strength is fixed at 1 for this campaign.
  *Structural ceiling:* the slider delta lies in the ≤8-dimensional
  column space of `up`, whatever the routing does.
- **Data:** random token sequences, length 12, ids in [3,48).
  256 train sequences / 128 held-out sequences, disjoint seeds.
  Teacher/neutral/memory states are harvested once (backbone frozen,
  adapter at the band exit, so harvesting is exact, not an
  approximation).
- **Context (direct game):** `context = MLP_ctx([token_embedding, n])`,
  a 32-dim vector per position, part of the critic. The context is the
  *only* pairing information the direct critic ever receives — it never
  sees `y_t` as an input.

## The three formulations on the leaderboard

1. **Direct game** — `D(y, context)`, MLP critic (64+32 → 128 → 128 → 1),
   vanilla BCE GAN, non-saturating generator loss, 2 critic steps per
   generator step. No teacher state enters D.
2. **Teacher-anchored critic (incumbent)** —
   `D(y | n, t) = bias − learned_distance(y − t, n)`, trained with a
   hinge loss on the score, generator loss = −score(fake), i.e. a
   learned paired distance. `learned_distance` is bounded and
   full-rank: `0.5·mean(a(n)⊙d²) + 0.5·mean(b(n)⊙(Wd)²)` with
   a(n) ∈ (0,2)^64, b(n) ∈ (0,2)^16 learned per-dimension scales
   (zero-init ⇒ the metric starts as plain MSE) and W a fixed
   orthonormal projection; `dist(0, n) = 0` by construction, so a real
   sample scores exactly `bias`. (The unbounded free-projection form
   was tried first at seed time and failed by scale race + null-space
   drift — see LEDGER.) This critic is a *different signal* from the
   direct game — that difference is the object of study, not a detail.
3. **Memory-augmented anchored critic (incumbent, the real project's
   best)** — student additionally predicts the pass-2 memory:
   `m_hat = n + MLP(n)` (zero-init output, starts at identity), feeds
   it into the slider (`ctrl = (n + m_hat)/2`), and the critic averages
   two learned-distance scores: band response `(y_g − y_t, n)` and
   memory `(m_hat − m_t, n)`.

All methods (v1 text; superseded by the Amendment for the engine):
same harvested data, same backbone, same held-out set, and — in v2 —
the same ParticleGAN EMPF recipe, batch and convergence budget, with
formulations differing only in critic design / conditioning / response
augmentation. **Training is adversarial only.** MSE/KL/cosine are
evaluation diagnostics, never training objectives — with one labelled
exception: the *oracle ceiling probe* (regression-trained copy of the
same slider) exists only to bound reachability, is marked
DIAGNOSTIC-ONLY in every table, and is ineligible as a campaign method.

## Metrics

**Primary (the hill):**
- `paired_mse` — mean ‖y_g − y_t‖² per position on held-out data,
  each candidate scored against *its own input's* teacher.
- `paired_mse_ratio` — paired_mse / no-adapter baseline paired_mse.
- `pair_id_accuracy` — fraction of positions whose paired teacher is
  the nearest (MSE) among 8 candidate teachers: the paired one plus the
  7 teacher responses whose *neutral* states are closest to this
  position's neutral. (Random rivals saturate at 1.0 even for the
  no-adapter baseline — unrelated responses are simply far away. The
  hard, neutral-nearest version is the one that measures pairing.)

**Diagnostics only (never the hill, never a training loss):**
- `pooled_meanstd_dist` — pooled mean/std distance to the teacher pool.
- `paired_cosine`, critic accuracy (held-out), generator-gradient
  alignment: cosine between −∂(gen loss)/∂y_g and the paired direction
  (y_t − y_g) — measures failure mode (1) directly.
- Swap diagnostic: candidate = another input's teacher response.
  Pooled distance 0 by construction; a correct leaderboard must rank
  it as failing on the paired metric.

## The three required phenomena (verified at seed time, in LEADERBOARD.md)

1. **Pooled-vs-paired trap:** the swap candidate is pooled-perfect and
   paired-terrible.
2. **D-separates-but-gradient-is-useless:** the direct critic reaches
   high held-out accuracy while its gradient alignment and paired_mse
   improvement lag the anchored critic's.
3. **Reachability ceiling:** the analytic top-8 energy fraction of the
   teacher band delta and the oracle probe's paired_mse floor are both
   > 0 — no method on this leaderboard can reach paired_mse = 0, and
   the campaign is judged *relative to the incumbents*, not to zero.

## Success bar — what "cracked it" means

A Phase-2 iteration **cracks it** when a *direct-game* formulation
(no teacher state as a critic input, no regression term anywhere in
training) reaches, on the frozen held-out set:

- `paired_mse ≤ 1.05 ×` the seeded teacher-anchored critic's paired_mse, **and**
- `pair_id_accuracy ≥` the seeded anchored critic's, **and**
- the result holds as the mean of 3 seeds (campaign seed + 2 neighbours)
  run with the winning configuration.

Matching pooled metrics does **not** count. A win that secretly routes
teacher information into the critic or the generator loss is a
regression in disguise — the log must say so and the entry is rejected.

If 30 iterations do not crack it, the deliverable is the sharpest
measured characterization of *why not*: which of the two tension terms
(gradient usefulness vs reachability) binds, at what measured values,
and the next hypothesis that would change the answer.
