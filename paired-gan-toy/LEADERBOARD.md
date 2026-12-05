# Paired-GAN Toy — Leaderboard

Primary metric: **held-out paired_mse** (lower is better). Secondary
gate: **pair_id_accuracy**. Pooled distance is a diagnostic only.

**Formulation (pinned, Mikkel's correction 2026-12-04):** the
released base formulation of ParticleGAN — **particlegan 0.16.0 +
particle-sliders-core 0.16.0, preset `unified_v17`** (the package
DEFAULT_RECIPE), via `toy_pgan.py` on pop-os (A6000). Raw JSON in
`results-pgan16/`. Seed 20261204 unless noted. The earlier EMPF board
(PG 0.12.0 / core 0.15.3) is superseded — kept at the bottom for the
record.

## 🏆 Current leader: PAIRFORM-ARCHG-S015 (paired form D([G(x), neutral], [target, neutral]) — Branch G + SN MLP pair encoder, sigma 0.15, stock unified_v17, PG 0.16.2) — 3-seed mean paired_mse 0.1117, pair_id 0.936

**Board change (2026-12-05, paired-form campaign):** the
paired form takes the board on the canonical protocol —
`pairform-archg-s015` scores 3-seed paired_mse **0.1117**
(0.1036 / 0.1166 / 0.1150) vs arch-winner's 0.1121, with
pair_id **0.936** vs 0.907. Full-depth context (both
deepened to n=9 by the campaign): arch-winner **0.1131 +-
0.0049 / 0.908**, pairform-archg-s015 **0.1160 +- 0.0066 /
0.934** — at matched n the residual game is ~0.003 ahead
on mse (inside either sd: a dead heat), and the paired
form is ahead on pair_id at every n. The board is held on
the canonical 3-seed protocol; the n=9 record is stated
here so the claim carries its own caveat. Previous leader: ARCH-WINNER
(Anima Branch G + per-position gmix D, stock unified_v17,
PG 0.16.2) — 3-seed mean paired_mse 0.1121, pair_id 0.907

**Board change (2026-12-05, winner cross-check):** `arch-winner`
— the arch lane's cycle28 dperpos architecture adapted to this
toy (rank 16, bank 256x4, branch width 96, per-position critic
scoring; stock ConditionalParticleGAN, formulation untouched) —
scores paired_mse **0.1121** (seeds 20261204/05/06: 0.1061 /
0.1136 / 0.1165, sd 0.0054) and pair_id **0.907**, beating the
previous leader's 0.2381 / 0.697 by ~53% on the primary metric.
See the architecture-family section below. Previous leader:
DIRECT game — spectral-norm local critic + sigma 0.5 — paired_mse 0.2332 (seed 20261204), 3-seed mean 0.2381

**🎯 BAR MET (3-seed verified, 2026-12-04):** the direct-game entry
`direct-local-sn-sigma05` scores paired_mse **0.2381** (mean of
seeds 20261204/05/06: 0.2332 / 0.2389 / 0.2421) **≤ 0.2598** and
pair_id **0.697** (0.676 / 0.739 / 0.677) **≥ 0.675** — no teacher
state in the critic, no regression term in training. On the
campaign seed it edges the previous leaders (memory-augmented
anchored 0.2360, plain anchored 0.2362 — themselves a dead tie);
its 3-seed mean is statistically level with them. The claim is
parity *without the teacher anchor*, which is what the bar asked
for. Previous leader (memory-augmented anchored, 0.2360) is now
second; the tie note for the two anchored entries stands.

## Seeded entries (unified_v17, 3000 steps, batch 32 — all converged)

| entry | paired_mse | ratio vs base | pair_id | cosine | pooled | steps (wall) |
|---|---|---|---|---|---|---|
| **🏆 memory-augmented anchored** | **0.2360** | 0.509 | 0.680 | 0.959 | 0.0211 | 3000 (850 s) |
| teacher-anchored critic | 0.2362 | 0.510 | 0.677 | 0.959 | 0.0204 | 3000 (470 s) |
| no-adapter baseline | 0.4634 | 1.000 | 0.581 | 0.922 | 0.1945 | — |
| direct game | 0.5148 | 1.111 | 0.586 | 0.915 | 0.0231 | 3000 (478 s) |

Convergence (paired_mse at checkpoints):
- anchored: 0.2394 @250 → 0.2355 @2000 → 0.2362 @3000 — plateaued by ~250–500 steps.
- memory: 0.2394 @250 → 0.2360 @3000 — plateaued by ~250 steps. Memory channel: predicted-memory MSE **0.0202** vs neutral-as-memory baseline 0.1101 (−82%).
- direct: 0.3714 @250 → **0.3692 @500 (best)** → 0.3911 @1000 → 0.4526 @2000 → 0.5148 @3000. Under unified_v17 the direct game *learns first* (beats baseline by 500 steps), then degrades monotonically as the critic separates (final d_loss 0.031, g_adv 17.3). Same failure signature as EMPF, slower and from a better peak — the critic-signal problem (FM-1), now with a measurable early window Phase 2 can attack (dynamics: d_lr_mult, update balance, sigma).

## The bar (unchanged form; numbers per Mikkel's go, 2026-12-04)

A direct-game formulation cracks the campaign at, mean of seeds
20261204/05/06: **paired_mse ≤ 0.2598 AND pair_id ≥ 0.675**, no
teacher state in the critic, no regression term in training,
converged budget with training length recorded. Pooled wins don't
count. Note the incumbents now sit *below* the bar's absolute number
(0.236) — the bar stays as set; beating it means the direct game
reaches incumbent-class paired quality without the teacher anchor.

## Paired-form entries — D([G(x), neutral], [target, neutral]) (stock PG 0.16.2, critic form: paired)

Formulation: stock `ConditionalParticleGAN` / `unified_v17`,
particlegan **0.16.2** — no custom host, no custom loss. The
paired shape is a critic ARCHITECTURE (`PairedFormCritic`):
cond = [target, neutral]; the critic reconstructs the
candidate (target + rs·sample, common noise on both branches)
and scores psi([candidate, neutral]) − psi([target, neutral])
through a shared per-position pair encoder. 3000 steps,
batch 32, seeds 20261204/05/06 for verified entries.

**🎯 FOUND (2026-12-05): the paired form is learned inside
the latest ParticleGAN formulation.** Two configs clear the
FOUND bar (3-seed paired_mse ≤ 0.2598 AND pair_id ≥ 0.675):

| entry | paired_mse (3-seed) | pair_id (3-seed) | per-seed mse |
|---|---|---|---|
| **pairform-sn-s025** | **0.2508** | **0.680** | 0.2434 / 0.2620 / 0.2471 |
| **pairform-sn-s025-w256** | **0.2534** | **0.685** | 0.2486 / 0.2568 / 0.2547 |

Recipe: SN-bounded MLP pair encoder (width 128 / 256),
sigma 0.25, house slider G. Full wave-by-wave record in
LEDGER.md (paired-form campaign sections).

**Composition with the board architecture (verified):**
the paired form on the Branch G, by sigma dose (3-seed
means): s05 **0.1570 / 0.808** (5-seed 0.1579 / 0.820),
s035 **0.1391 / 0.883** (5-seed 0.1402 / 0.884), s025
**0.1257 / 0.907** (5-seed 0.1265 / 0.908), s015
**0.1117 / 0.936** (5-seed 0.1147 / 0.934) — the last of
these takes the board (see the leader note above). The paired
form was G-starved: the same encoder that plateaued at
0.2688 on the house slider reaches the board's class on the
Branch reachable set. The gmix pair encoder
(`pairform-arch*`) FAILS in siamese form (0.545–0.680,
separation without teaching) — the plain slope-bounded psi
is the paired form's encoder; the gmix geometry only works
in the residual game.

Near-misses (3-seed, mse bar missed): pairform-sn-s035
0.2653 / 0.676; pairform-sn-s05-w256 0.2685 / 0.675.
Key negatives: free (unbounded) psi fails at every sigma
and timescale (finals 0.66–2.09); d_lr_mult monotonically
hurts in-engine (the host's timescale law does not transfer).

## Round 2 — relativistic paired host entries (labelled section)

These run on the **reviewed core arm** (`engine=RelativisticPairedHost`,
Mikkel's D([G(n),n],[t,n]) form) — NOT the stock engine, so they are
listed separately and are NOT ranked against the stock-engine entries
above without this label. A pairwise arm takes the overall lead only
on a 3-seed mean paired_mse < 0.2381 with pair_id >= 0.675. Eras:
waves 1–3 PG 0.16.0, waves 4+ PG 0.16.2 (host path is
era-insensitive by construction; labels kept for discipline).
Full per-test log with hypotheses and mechanism reads: LEDGER.md,
"Round 2 — test log".

Verified pair forms (canonical 3-seed protocol, seeds
20261204/05/06; deep-n estimates from the full night in notes):

| entry | 3-seed paired_mse | pair_id | note |
|---|---|---|---|
| pair-local-r1r2-l5-con-dlr003 | 0.2424 | 0.686 | deep-n: **0.2451 ± 0.028 (n=73), pair_id 0.701** |
| pair-local-r1r2-l2-con-dlr003 | 0.2442 | 0.688 | deep-n: **0.2475 ± 0.018 (n=74), pair_id 0.692** — tightest spread |
| pair-local-r1r2-l35-con-dlr003 | 0.2468 | 0.686 | deep-n: 0.2582 ± 0.072 (n=28) — fragile dose at slow D |
| pair-local-r1r2-l2-dlr003 (minimal, no con) | 0.2521 | 0.675 | the stripped recipe: RpGAN + R1R2 + slow D |
| pair-local-r1r2-l35-con (fast D) | 0.3290 | 0.637 | pre-timescale best verified form |

**No pairwise arm takes the overall lead** under the board rule
(3-seed mean < 0.2381): best is 0.2424. The pair family's verified
class (0.242–0.247, pair_id ~0.69–0.71) is statistical parity with
the pointwise winner (0.2381) and the anchored leaders (0.2360) —
achieved with no teacher anchor, no residual term, no regression
loss. **Leader unchanged: the stock-engine direct winner
(0.2381) still leads overall.**

Round-2 mechanism summary (246 runs, waves 1–31): the paired game
diverges out of the box on a **distance-from-neutral shortcut**
(at init candidate == neutral, target is a full teacher-delta away;
D wins on magnitude, G is pushed away from neutral — pair-local
16.59, d_loss 0). Slope-limiters (SN, R1+R2 penalty) let it teach;
pairing pressure (con/xneut) adds real signal only once stabilized.
Every fast-D form peaks at paired ~0.23–0.25 by step 250
(seed-invariant) then degrades as D keeps adapting against the
converged G. The binding axis is the **critic's training
timescale**: degradation ("ruin") onset scales with 1/d_lr_mult
(1.0 → <250 steps; 0.1 → ~1000; 0.045 → ~2500; 0.03 → ~3000–4500;
0.015 → ~4500–6000); at the standard 3000-step budget, dlr 0.03
ends the game just before ruin, with monotone-improving
trajectories and collapsed seed variance (spread 0.023 vs 0.135).
Scope conditions, measured: the law holds for the free
per-position critic only — SN critics are under-taught at slow D
(0.4785), the global critic is not rescued (1.202), the pointwise
winner does NOT improve at dlr 0.03 (control: 0.2522 vs its own
0.2381), and the memory channel is not taught in pair form at any
timescale (mem MSE 0.44 vs anchored form's 0.0202). Relativistic
hinge is dead in this host at any usable margin (flat region
swallows the ~0.01 initial gaps).

## Architecture family — Anima Branch/gmix (PG 0.16.2, stock engine)

Mikkel's order (2026-12-05 06:47 MT): the arch lane's cycle28
winner, adapted to this toy, on the newest ParticleGAN. Both
entries run through the STOCK ConditionalParticleGAN
(unified_v17, particlegan 0.16.2) — only the G/D architecture
differs from the seeded entries above. Same toy problem, same
metrics: these numbers ARE comparable to the board (the arch
lane's own-toy 0.0726 is a different problem instance and is
not compared here).

| entry | paired_mse | pair_id | cosine | pooled (meanstd) | steps (wall) |
|---|---|---|---|---|---|
| **🏆 arch-winner (3-seed mean)** | **0.1121** | **0.907** | 0.981 | 0.0035 | 3000 (~1310 s ea) |
| arch-winner seed 20261204 | 0.1061 | 0.928 | 0.982 | 0.0033 | 3000 (1312 s) |
| arch-winner seed 20261205 | 0.1136 | 0.915 | 0.981 | 0.0035 | 3000 (1343 s) |
| arch-winner seed 20261206 | 0.1165 | 0.878 | 0.980 | 0.0037 | 3000 (1277 s) |
| arch-base (seed 20261204 only) | 0.2459 | 0.701 | 0.957 | 0.0142 | 3000 (1358 s) |

Convergence (paired_mse at checkpoints, d_loss in parens):
- arch-winner s04: 0.1408 (0.56) → 0.1257 (0.51) → 0.1169 (0.56) → 0.1099 (0.56) → **0.1061** (0.64). Monotone; d_loss in the healthy ~0.5 band at every checkpoint, all three seeds (range 0.47–0.64) — the gmix critics never separate.
- arch-base s04: 0.2905 (0.33) → 0.2544 (0.21) → 0.2547 (0.22) → 0.2504 (0.14) → **0.2459** (0.11). Steady but shallow; d_loss drifts down all run (critic slowly separating) without ruining G inside the budget.

Read: the winner's deltas transfer to this toy, decisively.
arch-base lands at incumbent class (0.2459 ≈ anchored 0.236),
so the delta package — rank 16 + bank 256 + branch width 96 +
per-position scoring — is worth ~0.134 paired_mse on this
problem too. Note the winner also beats this toy's old
MSE-oracle probe (0.2197): that probe was trained on the old
rank-8 house geometry, so the "ceiling" was geometry-bound —
the rank-16 Branch geometry enlarged the reachable set itself.

## Diagnostics (not ranked)

- **Swap control:** paired 2.7233 at pooled exactly 0.0000 (v2 harvest; formulation-independent — the metric suite still separates paired from pooled).
- **Oracle ceiling probe** (MSE-trained slider, diagnostic only): 0.2197. Incumbents sit ~7% above this floor under unified_v17.
- **Reachability ceiling (analytic, band-level):** top-8 singular directions of the slider's response Jacobian hold 55.0% of the teacher band-delta energy.

## Candidate formulations (LITERATURE.md; PRs against this branch)

Re-measured under unified_v17 (3000 steps, seed 20261204,
`results-pgan16/candidates/`):

| candidate | paired_mse | pair_id | verdict |
|---|---|---|---|
| local (per-position) critic — PR #3 | **0.3116** (peak 0.2630 @250) | 0.654 | best direct-game result yet; still degrades as D separates — **standing best direct-game configuration**, Phase 2 starts here |
| projection discriminator — PR #2 | 0.6003 | 0.595 | rejected (degrades after @250; d_loss 0.016) |

(Under EMPF both were catastrophic — 765.68 and 54.58. unified_v17
tames the blow-ups; the early-peak-then-degrade signature remains
the thing to kill.)

## Phase-2 iterations (one change each vs standing best direct-local)

| iter | change | paired_mse | pair_id | verdict |
|---|---|---|---|---|
| 1 | direct-local + d_lr_mult 0.25 (TTUR) | 0.3051 | 0.664 | rejected — flatter mid-training, endpoint margin inside noise, degradation delayed not cured; standing best unchanged (direct-local 0.3116) |
| 2 | direct-local + sigma 2.0 | 0.3642 | 0.620 | rejected — less separation (d_loss 0.17) but worse pairing; noise degrades gradient information |
| 3 | direct-local + response_scale 2.0 | 0.3445 | 0.627 | rejected — same lesson via residual gain; direction binds, not saturation |
| 4 | direct-local + d_lr_mult 0.1 (TTUR) | 0.2701 | 0.665 | adopted, then superseded by iter 5 — first monotone-improving trajectory; 3-seed verification queued |
| 5 | **spectral-norm local critic** | **0.2573** | 0.648 | **ADOPTED — standing best direct-game configuration** (peak 0.2418 @250; d_loss 0.537, critic never separates); 3-seed verification queued |
| 6 | FiLM local critic | 0.3102 | 0.635 | rejected — critic still separates (d_loss 0.042); conditioning style not the binding lever |

| iter | change | paired_mse | pair_id | verdict |
|---|---|---|---|---|
| 7 | SN + d_lr_mult 0.25 | 0.2699 | 0.667 | rejected — TTUR doesn't stack on SN |
| 8 | SN critic width 256 | 0.2506 | 0.666 | adopted briefly; superseded by iters 10–11 (its verification seeds never ran — recorded honestly) |
| 9 | SN + memory head (direct) | 0.2544 | 0.664 | rejected as best; positive signal — generator-side memory prediction helps without an anchored channel |
| 10 | SN + slider rank 16 | 0.2462 | 0.660 | adopted briefly — reachability (FM-2) measurably binds; verification queued |
| 11 | **SN + sigma 0.5** | **0.2332** | **0.676** | **ADOPTED — standing best direct**; single-seed clears both bar numbers and edges the leader; 3-seed verification in flight |
| 12 | SN + base lr 0.007 | 0.2531 | 0.661 | rejected |

**Standing best direct-game configuration: `direct-local-sn-sigma05`
(spectral-norm local critic, engine sigma 0.5) — paired_mse 0.2332,
pair_id 0.676** (seed 20261204); **3-seed verified: mean 0.2381 /
0.697 — BAR MET.** Verified also-rans: direct-local-sn 3-seed mean
**0.2603 / 0.674** (bar missed by 0.0005 / 0.001);
direct-local-dlr01 3-seed mean 0.2832 / 0.672. Campaign stopped at
the breakthrough per its stop conditions (iterations 13–30 not
run).

## Superseded board — EMPF preset, PG 0.12.0 / core 0.15.3 (record only)

| entry | paired_mse | pair_id | steps |
|---|---|---|---|
| 🏆 (then) memory-augmented anchored | 0.2445 | 0.684 | 3000 |
| teacher-anchored critic | 0.2474 | 0.675 | 3000 |
| direct game | 1.1108 (diverged) | 0.566 | 3000 |
| baseline | 0.4634 | 0.581 | — |
