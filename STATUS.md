# Status — verification record

Everything below was actually run, on this machine (CPU only), on
2026-12-01. Nothing here is a claim about a real model: the toy is a
tiny random Llama and pseudo-prompt token ids.

## Environment

- Python 3.12.3, torch 2.15.0+cpu, transformers 5.25.0, pytest 9.2.0,
  safetensors 0.8.0
- No GPU used. No training run anywhere. Framework used for nothing.

## Test suite

```
$ python -m pytest tests/ -q
.........                                                                [100%]
9 passed in 44.72s
```

Coverage: T=1 looped == stock bit-exact; depth switching 1 -> 3 -> 1;
band validation; slider zero start at strength 1; bit-exact bypass at
strength 0 with a non-zero projection; strength range validation;
harvest shapes and `delta == h(T=3) - h(T=1)` identity; training moves
only the slider (base frozen, zero-init up-projection trains away from
zero); checkpoint save/load round-trip reproducing trained logits
bit-exactly; end-to-end sweep pulling the student toward the teacher.

## Toy end-to-end run

```
$ python experiments/toy-deloop/run_toy.py --out runs/toy
```

Harvest (16 calibration batches of 24 tokens, band = layers [2, 6) of 8):

```json
{
  "shape": [16, 24, 64],
  "delta_norm_mean": 0.7765,
  "student_norm_mean": 0.4056,
  "relative_delta": 1.9142,
  "delta_cosine_to_student": 0.5168
}
```

(At toy scale with random weights the loop delta is *larger* than the
T=1 hidden norm — expected for an untrained stack, and exactly the kind
of reading the harvest report exists to surface before training.)

Training, 24 steps over the calibration batches (first -> last):

```
step 1:  kl 0.00691, hidden_mse 0.00949
step 24: kl 0.00224, hidden_mse 0.00309
```

Held-out strength sweep (8 held-out batches):

| mode | KL to T=3 | band-exit MSE | band-exit cosine | argmax agreement |
|---|---|---|---|---|
| T=3 teacher | 0 | 0 | 1 | 1 |
| T=1 (slider off) | 0.0080 | 0.0090 | 0.7225 | 0.2500 |
| T=1 + slider @ 0.25 | 0.0064 | 0.0080 | 0.7664 | 0.2708 |
| T=1 + slider @ 0.5 | 0.0057 | 0.0073 | 0.7738 | 0.3229 |
| T=1 + slider @ 0.75 | 0.0057 | 0.0069 | 0.7640 | 0.3333 |
| T=1 + slider @ 1 | 0.0060 | 0.0069 | 0.7472 | 0.3229 |

Artifacts written by the run: `runs/toy/deloop-slider.pt`,
`runs/toy/results.json`, `runs/toy/results.md` (git-ignored; regenerate
with the command above).

## Bugs found and fixed during the build

1. **Slider state_dict swallowed the base model.** Storing the attached
   band as a plain attribute made `nn.Module` register it as a
   submodule, so a "slider checkpoint" contained the band's base-model
   weights and failed to load into a fresh slider. Fixed by holding the
   band reference via `object.__setattr__`; covered by the round-trip
   test.
2. **First e2e configuration underweighted the hidden loss**, so
   band-exit cosine did not improve even as MSE and KL fell. The e2e
   test's training config now weights the band-exit term explicitly
   (`hidden_weight=3.0`, 40 steps); the shipped toy config keeps the
   balanced default and still shows the pull on every metric.

## Not done (by design)

- No real weights wired or trained. Inkling-2-Mini is a declared target
  (`configs/inkling-2-mini.json`); the run plan is in the README and the
  go is Mikkel's.
- The production ParticleGAN game binding is planned. The toy path trains
  the same slider geometry by direct distillation. See the README for the
  current target runtime.
