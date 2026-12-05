# The Paired Form, Learned Inside ParticleGAN

**Campaign writeup — paired-GAN toy lane, 2026-12-05**
Branch `paired-gan-toy`, closing commit `113fb9e`. Full record: `LEDGER.md`, `LEADERBOARD.md`, `results-pgan/` (88 `pf-*.json`).

## Verdict

`D([G(x), neutral], [target, neutral])` — target on one side, `G(x)` on the
other, both paired with the neutral — **can be learned, inside the latest
ParticleGAN formulation with no trainer variation**, and its best
configuration takes the toy's board:

| config | paired_mse (3-seed) | pair_id (3-seed) |
|---|---|---|
| **pairform-archg-s015** | **0.1117** | **0.936** |
| arch-winner (previous leader) | 0.1121 | 0.907 |
| direct-local-sn-sigma05 | 0.2381 | 0.697 |
| memory / anchored (with the diff) | 0.2360 / 0.2362 | 0.680 / 0.677 |
| no-adapter baseline | 0.4634 | 0.581 |

Deepened to matched n=9, the top two are a statistical dead heat on
paired_mse (0.1160 ± 0.0066 vs 0.1131 ± 0.0049), with the paired form ahead
on pair_id at every n (+0.026 at n=9). The paired form also cleared the
campaign bar on the *original house slider* (pairform-sn-s025:
0.2508 / 0.680) before the architecture compositions ran.

## The task

Given a pretrained network and a reference response per input, train a
small shared adapter (a LoRA / particle slider) so the distribution of
`G(x)` — the frozen network plus adapter — is pulled to the target
distribution, per input. Responses swapped between inputs leave the
pooled distribution unchanged while breaking both pairs, so the metric
that matters is paired: `paired_mse` against each input's own target,
and `pair_id` (the response must be nearest its own target among
rivals). MSE/cosine are diagnostics only; training is adversarial,
always.

## The restriction and the construction

The formulation is **stock**: `ConditionalParticleGAN`, preset
`unified_v17`, particlegan **0.16.2** (pin-removed core), recipe penalty
and recipe optimizers, 3000 steps, batch 32. No custom host, no custom
loss. (An earlier custom-host study of the same form exists in the
ledger as a record; it is not what any of these numbers ran on.)

The paired shape lives entirely in the **critic architecture**, using
two facts about the stock engine, both verified in its source:

1. The harness owns the per-row condition. For pairform runs the
   condition is the reference pair itself: `cond = [target, neutral]`.
2. The engine builds its fake sample *from* the real draw:
   `d_fake = eps + (G(x) - target) / response_scale`, with the *same*
   `eps` on both branches.

The critic (`PairedFormCritic`) therefore reconstructs the candidate
from the engine's own sample:

- real branch: `candidate = target + rs * sigma * eps`
- fake branch: `candidate = G(x) + rs * sigma * eps`

— a paired comparison under **common noise** — and scores it through a
**shared pair encoder** `psi`:

```
score = psi([candidate, neutral]) - psi([target, neutral])
```

No raw candidate−target difference exists anywhere in the module, so
the form cannot collapse into the anchored critic
(`b - dist(G(neutral) - target, neutral)`) in disguise: the comparison
lives in the learned pair-relation space, which is the relativistic
mechanism itself. `x` for the generator is the neutral (band state),
as specified; the goal — pulling the LoRA's output distribution to the
target across the frozen network — is what the adversarial gradient
optimizes.

## The winning recipe

- **G:** the arch lane's cycle28 Branch geometry (rank 16, bank
  256×4, branch-MLP width 96, alpha 8, zero-init up), in this toy's
  band-exit form.
- **D:** `PairedFormCritic` with a per-position MLP pair encoder
  (width 128) under **spectral norm on every linear**.
- **Engine knobs:** sigma **0.15**; everything else at the
  `unified_v17` recipe defaults.
- Healthy-run signature: d_loss in the **0.78–0.83** band (higher than
  the pointwise game's ~0.5, because the real-branch score is only a
  noise-perturbation difference).

Sigma ladder on the Branch G (3-seed means): sigma 0.10 → 0.1137,
**0.15 → 0.1117**, 0.25 → 0.1257, 0.35 → 0.1391, 0.50 → 0.1570.

## What made it learn — the mechanism account

- **The pair encoder's slope bound is the single necessary
  ingredient.** Free (unbounded) encoders failed at *every* sigma and
  *every* timescale (finals 0.66–2.09 against the 0.4634 baseline) —
  by saturation at high sigma and by cliff fields at low sigma. The
  score is a *difference of two psi passes*, doubling the stakes on
  each pass's slope. Spectral norm on psi is what defused the
  distance-from-neutral shortcut in practice: at init the candidate
  *is* the neutral, so an unbounded pair critic separates on sample
  magnitude alone.
- **The sigma response inverts in paired form.** In the pointwise
  game, sigma softens; here, sharper common noise makes a *sharper
  pair comparison*, and the verified dose bottoms at 0.25 (house G)
  and 0.15 (Branch G). A steeper seed-04 gradient below that was
  seed flattery — verified means bottom where reported.
- **The custom-host round's timescale law does not transfer
  in-engine.** `d_lr_mult` hurt monotonically on every G and every
  encoder. The recipe's own penalty already sets the critic's
  effective timescale; slowing D only starves it.
- **G capacity was the starved term all along.** The *same* encoder:
  0.2688 (house slider) → 0.1570 (Branch G) → 0.1117 (Branch G +
  sigma dose). The toy's old 0.2197 "MSE-oracle floor" was a
  rank-8-geometry artifact, not a property of the problem.
- **The gmix pair encoder fails in siamese form at every dose**
  (0.568–0.654): attention-psi keys on absolute pair fingerprints
  and separates without teaching. The plain per-position MLP is the
  paired form's encoder; width > 128 and depth 3 are neutral.
- **response_scale is not degenerate with sigma** (rs2 → 0.1660):
  the engine's penalty sees the scaled sample.

## Provenance

All runs: pop-os (2× A6000), `PYTHONPATH=/tmp/pgan-libs162-fixed`,
metrics self-report `engine=ConditionalParticleGAN`,
`preset=unified_v17`, `pg_version=0.16.2`. Two wiring incidents during
the campaign (dlr entries crashing as constructor kwargs; a duplicated
sigma block silently re-seeding three arms) were caught by auditing
the JSONs' recorded fields, corrected, and re-run — the corrected runs
are the ones reported, and both incidents are logged in the ledger.

## Next hypotheses (not run)

1. **Memory in pair form.** The target side as `[y_t, m_t]` is
   expressible in the same construction — does the paired form's
   pair_id edge grow with the memory channel the custom-host round
   could not teach at any timescale?
2. **Sigma-bottom resolution with n-first screening** (screen
   sigma 0.10 / 0.075 at n=5 before trusting any single seed).
3. **Transfer.** The winning recipe (SN pair encoder, sigma 0.15,
   Branch G) on the real Inkling problem. The toy's answer is that
   the formulation was never the obstacle; G geometry and psi slope
   were.
