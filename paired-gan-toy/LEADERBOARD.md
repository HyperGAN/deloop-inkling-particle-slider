# Paired-GAN Toy — Leaderboard

> ⚠️ **SUPERSEDED BOARD (2026-12-04, Mikkel's correction):** every
> number below was measured under the **EMPF preset** (PG 0.12.0 /
> core 0.15.3). Per the correction, the campaign trains on the
> **released base formulation: particlegan 0.16.0 + core 0.16.0,
> preset `unified_v17`**. In particular the direct game's divergence
> (1.1108) is an **EMPF-specific verdict** until re-measured — Phase 2
> does not build on it. This board is kept for the record and will be
> replaced by the unified_v17 board (install of core 0.16.0 pending
> Mikkel's go — see LEDGER).

Primary metric: **held-out paired_mse** (lower is better). Secondary
gate: **pair_id_accuracy**. Pooled distance is a diagnostic only.
All ranked entries are trained through the production ParticleGAN
core (`ConditionalParticleGAN`, EMPF preset, PG 0.12.0 / core
0.15.3) via `toy_pgan.py` on pop-os (A6000). Raw JSON in
`results-pgan/`. Seed 20261204 unless noted.

## 🏆 Current leader: **memory-augmented anchored critic** — paired_mse 0.2445

(Seeded 2026-12-04. The teacher-anchored critic is statistically tied
with it — 0.2441 at its best checkpoint vs 0.2474 at the shared final
budget; the memory variant leads on the final-budget number and on
pair_id. Lead changes are flagged here and reported when they happen.)

## Ranked entries (ParticleGAN, converged budgets)

| entry | paired_mse | ratio | pair_id | cosine | pooled | steps | status |
|---|---|---|---|---|---|---|---|
| **memory-augmented anchored** 🏆 | **0.2445** | 0.528 | **0.684** | 0.957 | 0.0229 | 3000 | incumbent (real project's best form) |
| teacher-anchored critic | 0.2474 | 0.534 | 0.675 | 0.957 | 0.0199 | 3000 | incumbent to beat |
| no-adapter baseline | 0.4634 | 1.000 | 0.581 | 0.922 | 0.1945 | — | reference |
| direct game (EMPF recipe defaults) | 1.1108 | 2.397 | 0.566 | 0.852 | 0.2284 | 3000 | **diverged** — see below |

Memory channel (memory entry): pass-2 memory prediction MSE 0.0192
vs 0.1101 for the neutral state itself (−83%) — the predicted memory
is genuinely learned through the core, as in the real project.

## Convergence (paired_mse at checkpoints — amendment 4)

| entry | 250 | 500 | 1000 | 2000 | 3000 | verdict |
|---|---|---|---|---|---|---|
| anchored | — | — | 0.2445 | 0.2441 | 0.2474 | plateaued by ~1000 |
| memory | 0.2577 | 0.2464 | 0.2459 | — | 0.2445 | plateaued by ~500–1000 |
| direct | 1.5709 | 1.4434 | 1.3155 | 1.0491 | 1.1108 | no plateau — divergent, critic loss ≈0.04–0.12 (total separation) throughout |

Entries count at the shared 3000-step budget; the incumbents had
converged well before it. The direct game was not starved — it was
given the same budget and the same recipe and moved *away* from the
target the whole run.

## Diagnostics (ineligible for ranking)

| entry | paired_mse | note |
|---|---|---|
| oracle ceiling probe (MSE-trained slider) | 0.2197 | DIAGNOSTIC ONLY — reachability floor for this adapter class (pair_id 0.731) |
| swap (another input's teacher response) | 2.7233 | pooled distance exactly 0.0000 — the pooled-vs-paired trap |
| v1 hand-rolled entries (toy.py, `results/`) | direct 0.4404 · anchored 0.2349 · memory 0.2325 | superseded by the ParticleGAN amendment — different engine and v1 coda; kept for the record, **not comparable** |

Ceiling references: oracle floor 0.2197 (the leader sits 11% above
it); top-8 singular directions of the teacher band delta hold 55.0%
of its energy (rank 8 of width 64 — structural).

## The bar (Phase 2)

A **direct-game** formulation cracks it at, mean of 3 seeds
(20261204/05/06):

- **paired_mse ≤ 0.2598** (1.05 × the anchored incumbent's 0.2474), and
- **pair_id_accuracy ≥ 0.675**,

with no teacher state entering the critic and no regression term in
training, at a converged budget with the training length recorded.
Pooled-metric wins do not count.

## Candidate PRs (from LITERATURE.md; all through the core, 3000 steps)

| candidate | paired_mse | verdict |
|---|---|---|
| projection discriminator (#1) — PR #2 | 765.68 | rejected — total separation, late blow-up |
| local / PatchGAN critic (#9) — PR #3 | 54.58 | rejected — best early reading (0.546 @250), then diverged |

Leader unchanged (memory-augmented anchored, 0.2445). Three free-form
critic architectures have now diverged through the core (concat 1.11,
projection 765.68, local 54.58) while the bounded distance-form
critic holds ~0.245 — see LEDGER's candidate notes.

## Phase-2 iterations

*(none yet — iterations run on the campaign cron; standing best
direct-game configuration = the seeded recipe-default direct game,
paired_mse 1.1108, i.e. the hill starts from a diverged baseline:
the first iterations are expected to be about training dynamics and
critic functional form, per the sweep in LITERATURE.md.)*
