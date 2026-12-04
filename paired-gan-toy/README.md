# Paired-GAN Toy

A faithful miniature of the paired-distribution GAN problem behind
deloop-Inkling: a looped (T=3) teacher, a one-pass (T=1) student with a
shared particle-slider adapter, and three critic formulations — the
direct adversarial game, the teacher-anchored critic, and the
memory-augmented anchored critic.

- `PROBLEM.md` — the frozen problem statement and success bar
  (read the Amendment at the top: ParticleGAN-only since 2026-12-04).
- `LEADERBOARD.md` — seeded entries (measured) + Phase-2 results,
  with the current leader named.
- `LEDGER.md` — campaign log: design decisions, then one entry per
  hill-climbing iteration.
- `LITERATURE.md` — arXiv/GitHub sweep of candidate techniques.
- `toy_pgan.py` — the campaign toy: everything trains through the
  production ParticleGAN core (ConditionalParticleGAN, EMPF,
  PG 0.12.0 / core 0.15.3).
- `toy.py` — the superseded v1 hand-rolled version; its entries are
  diagnostics only under the amendment.
- `results-pgan/` — raw JSON for the ranked (ParticleGAN) board;
  `results/` — the v1 diagnostics.

Run (pop-os GPU; core+PG live in /tmp/pgan-libs there — reinstall
with pip --target --no-deps from the pinned git commits if missing):

```
PYTHONPATH=/tmp/pgan-libs python toy_pgan.py --all --steps 3000 --outdir results-pgan
```

Training is adversarial only, through ParticleGAN. MSE/KL/cosine
appear only as evaluation diagnostics and in the labelled,
ineligible oracle ceiling probe.
