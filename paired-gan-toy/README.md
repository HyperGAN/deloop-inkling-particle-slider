# Paired-GAN Toy

A faithful miniature of the paired-distribution GAN problem behind
deloop-Inkling: a looped (T=3) teacher, a one-pass (T=1) student with a
shared particle-slider adapter, and three critic formulations — the
direct adversarial game, the teacher-anchored critic, and the
memory-augmented anchored critic.

- `PROBLEM.md` — the frozen problem statement and success bar.
- `LEADERBOARD.md` — seeded entries (measured) + Phase-2 results.
- `LEDGER.md` — campaign log: design decisions, then one entry per
  hill-climbing iteration.
- `toy.py` — the whole toy (backbone, harvest, critics, metrics).
- `results/` — raw JSON for every leaderboard entry.

Run (pop-os GPU, or any torch):

```
python toy.py --all --steps 500 --outdir results     # full seeded board, ~25 s on an A6000
python toy.py --method direct --out results/direct.json
```

Training is adversarial only. MSE/KL/cosine appear only as evaluation
diagnostics and in the labelled, ineligible oracle ceiling probe.
