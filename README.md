# Deloop — an Inkling Particle Slider

**Goal: take a model running with its core layers looped 3 times and pull
that behaviour back to a single pass.**

Recurrent-depth ("looped") models buy capability by running a band of core
layers several times per token — the Looped-Qwen adapter showed a frozen
125B model gaining accuracy per token at T=2/T=3 over its stock T=1. The
loop is not free: T=3 costs roughly 3x the core-band compute of T=1. This
project asks whether the loop's gain can be *compiled away*: harvest what
the extra passes actually add, and teach a small particle slider to add it
back in one pass.

```
teacher   = base model, core band looped T=3        (frozen)
student   = base model, core band looped T=1        (frozen)
          + particle slider at the band exit        (the only trained part)
objective = match the teacher: KL on logits + hidden-state match
            at the band exit
strength  = 0  ->  bit-exact stock T=1     (house rule, tested)
            1  ->  full learned loop-delta
```

Declared target: **Inkling-2-Mini** (see below). The machinery is
model-agnostic and is verified end to end on a tiny random decoder, on CPU.

## Status — honest version

**Machinery: built and verified at toy scale. Real training: not run.**

- 9/9 CPU contract tests pass; a toy end-to-end run (harvest -> 24
  distillation steps -> strength-sweep eval -> checkpoint save/load)
  completes and shows the sweep pulling the student toward the teacher on
  every metric. Actual outputs are recorded in [STATUS.md](STATUS.md).
- No real weights have been delooped. Wiring Inkling-2-Mini and training
  for real is a written plan (below), gated on Mikkel's go and on hardware
  that is not the Framework (his rule: no training there).

## Method

1. **Looped forward wrapper** (`looped.py`). A contiguous core band
   `[core_start, core_end)` of the decoder stack is replaced by a
   `LoopedBand` module that replays the band `T` times per forward. Entry
   layers before the band and coda layers after it run once, in the spirit
   of the Looped-Qwen adapter's entry/core/coda split. `T` is a runtime
   attribute (1/2/3); at `T=1` the wrapped model is bit-exact against the
   unwrapped one — same layers, same order, same arguments.
2. **Delta harvesting** (`harvest.py`). On a calibration set, capture the
   band-exit hidden states at T=1 and T=3. Their difference,
   `delta = h(T=3) - h(T=1)`, is the loop gain — the object the slider
   learns. The harvest report (`||delta|| / ||h(T=1)||`) is the first
   diagnostic of any run: near zero means nothing to deloop; huge means a
   rank-8 slider will not hold it.
3. **Particle slider** (`slider.py`). A routed particle projection at the
   band exit: a shared bank of 128 particles of dimension 4, a learned
   router mixing them per position, and a rank-8 up-projection scaled by
   the strength multiplier (alpha 8, the house geometry). Two invariants
   are load-bearing and tested:
   - *Zero start* — the up-projection is zero-initialised, so a fresh
     slider contributes exactly nothing at any strength.
   - *Bit-exact bypass* — at strength 0 the projection is skipped
     entirely; T=1 + slider @ 0 equals stock T=1 bitwise.
4. **Distillation** (`train.py`). The base is frozen; only the slider
   trains. Loss per batch: KL(teacher || student) on logits plus MSE
   between the student's post-slider band exit and the teacher's band
   exit. Teacher and student are the same weights at different depths —
   there is no second model to host.
5. **Evaluation** (`eval.py`). On held-out batches: T=1 vs T=1 + slider
   at strengths 0 / .25 / .5 / .75 / 1 vs the T=3 teacher — KL to teacher,
   band-exit MSE and cosine, greedy argmax agreement. A working deloop
   shows the sweep pulling every metric toward the teacher.

## Quickstart (toy, CPU, hermetic)

```bash
python -m venv .venv-dryrun
.venv-dryrun/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv-dryrun/bin/pip install transformers safetensors pytest
.venv-dryrun/bin/pip install -e .
.venv-dryrun/bin/python -m pytest tests/ -q        # 9 passed
.venv-dryrun/bin/python experiments/toy-deloop/run_toy.py --out runs/toy
```

The toy is a tiny random Llama (8 layers, width 64) with pseudo-prompt
token ids — no downloads, no GPU, no tokenizer. It proves the machinery;
its numbers say nothing about real models. Toy run, measured:

| mode | KL to T=3 | band-exit MSE | band-exit cosine | argmax agreement |
|---|---|---|---|---|
| T=3 teacher | 0 | 0 | 1 | 1 |
| T=1 (slider off) | 0.0080 | 0.0090 | 0.7225 | 0.2500 |
| T=1 + slider @ 0.25 | 0.0064 | 0.0080 | 0.7664 | 0.2708 |
| T=1 + slider @ 0.5 | 0.0057 | 0.0073 | 0.7738 | 0.3229 |
| T=1 + slider @ 0.75 | 0.0057 | 0.0069 | 0.7640 | 0.3333 |
| T=1 + slider @ 1 | 0.0060 | 0.0069 | 0.7472 | 0.3229 |

(Full outputs, including the harvest report, in [STATUS.md](STATUS.md).)

## Declared target: Inkling-2-Mini

`configs/inkling-2-mini.json` declares the target: the pinned
`thinkingmachines/Inkling-2-Mini` snapshot (revision
`6e7c8248f75265bdd4fbab5273304243b5d8c2cb`, the same pin the house
Inkling slider uses). It is **declared, not wired**:

- Real Inkling weights are packed NVFP4/MXFP8 served by the house native
  runtime, not a stock HF load; the wrapper must bind there, the way the
  Inkling bullet slider binds its projections inside the native tower.
- The core band is set from the pinned model's config at wiring time.
  Precedent: Looped-Qwen loops the middle band of its stack
  (layers [16..31] of 48). The config file's band fields are placeholders
  until then.
- Two wiring checks are owed before any real run: (a) the host runtime's
  layer dispatch must not index per-layer settings (e.g. sliding-window
  patterns) by *position in the shortened list* — band only same-type
  layers or dispatch by layer identity; (b) KV-cache semantics across
  recurrent passes must be decided explicitly (the toy runs cache-free).

## Runtime

The installed Deloop trainer uses direct PyTorch distillation. The planned
native ParticleGAN integration targets **Particle Sliders Core
(0.17.0-target — see the ruling note below)** and
**ParticleGAN 0.17.0**, using the upstream Unified v17 formulation for fresh
training with `ema_decay=None` and RAW weights. The native game is still
unwired. The separate Inkling v0.2.0 release checkpoint (RAW064.pt) retains
its original Core 0.14.4 runtime.
[ParticleGAN 0.17.0 release](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.17.0)

> **Version ruling (Mikkel, direct, 2026-12-08):** the family upgrades to the
> latest ParticleGAN everywhere. This supersedes the 2026-11-29 family
> standardization hold at ParticleGAN 0.12.0 / core 0.15.3 (Martyn's ruling,
> relayed by Mikkel then). Do not resurrect the 0.12 hold. The latest
> ParticleGAN release is **0.17.0** (PyPI, 2026-12-09; wheel sha256
> `5d52129818c3ebca9a89b74721da794176b29aa06a7e7e54dfe605c969b8924d`). The
> core repo has been bumped to the 0.16.2 ParticleGAN line (core PRs
> HyperGAN/particle-sliders#652 on main / #653 on develop, merged); a core
> bump to 0.17.0 follows, so this project cites core as **0.17.0-target**
> until that core bump lands. (Intermediate state: PR #4 merged the 0.16.2
> target on 2026-12-08; this change moves the target to 0.17.0, which
> landed on PyPI hours later.)

## Real-training run plan (not executed)

1. **Hardware.** One GPU of the 24-48 GiB class. Reference point: the
   house Inkling slider's fully-resident qualification peaked at
   17.78 GiB of CUDA allocations on an A6000. Candidates: pop-os at a
   GPU window, or a rented single-GPU box. **The Framework is excluded —
   Mikkel's rule is no training there** (CPU smoke tests only).
2. **Wire the target.** Bind the looped wrapper + slider into the native
   Inkling runtime at the pinned revision; run the two wiring checks
   above; verify T=1 bit-exactness against the stock native tower and
   strength-0 bit-exactness with the slider attached.
3. **Harvest.** Capture T=1/T=3 band exits on a real prompt calibration
   set; read the harvest report before training anything. If the
   relative delta is tiny, the honest result is "nothing to deloop" —
   stop and report.
4. **Distil.** KL + band-exit hidden matching, slider-only, strength
   held at 1 during training. Start from `configs/inkling-2-mini.json`'s
   budget shape and tune rates on the toy-proven sweep protocol.
5. **Gate on eval.** Held-out prompts: the strength sweep must pull KL,
   band-exit MSE/cosine and argmax agreement toward the T=3 teacher,
   with strength 0 still bit-exact. A sweep that only moves at strength
   1 with a broken 0 is a failed run, not a checkpoint.
6. **Export.** Save the slider checkpoint with its metadata (band,
   geometry, pinned revision, core version) next to the run's harvest
   and eval artifacts, in this repo's formats.

## Layout

```
pyproject.toml
configs/
  toy.json                  hermetic CPU toy run
  inkling-2-mini.json       declared target (not wired, not run)
src/deloop_inkling/
  looped.py                 LoopedBand wrapper, depth switching, capture
  slider.py                 routed particle projection + DeloopSlider
  harvest.py                T=1 vs T=3 band-exit delta harvesting
  train.py                  slider-only distillation + checkpointing
  eval.py                   strength-sweep evaluation vs the teacher
  model.py                  toy model / declared-target loading, freezing
  config.py                 run configuration
experiments/toy-deloop/
  run_toy.py                harvest -> distil -> eval -> checkpoint
tests/
  test_contract.py          bit-exactness, zero start, harvest, training,
                            checkpoint round-trip
  test_toy_e2e.py           the sweep pulls the student toward the teacher
STATUS.md                   measured outputs from the verification runs
```

[MIT license](LICENSE)
