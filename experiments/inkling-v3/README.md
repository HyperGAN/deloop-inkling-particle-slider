# The Inkling training experiments

[Try the released model](../../mini/README.md) · [Read the method](../../docs/method.md) · [See the comparison](../../docs/results.md)

The released **separate-896** student is a one-pass version of Inkling. It predicts two feedback signals with separate branches and shares a particle bank across those branches and all 24 attention projections. The two-pass and three-pass evaluations reuse its weights.

We also [converted the released PLoRA to standard PEFT LoRA](standard_lora/README.md) using Particle Sliders’ projection fitter. That step starts from the public 896-update adapter. It runs independently of the original training caches.

This directory contains the research code, including earlier comparisons. The [standalone runner](../../mini/) is the shortest way to answer a question or reproduce the published scores.

## Follow the released model through the code

| Question | Start here |
| --- | --- |
| Which parameters learn? | [Controller adapter](../../src/deloop_inkling/controller_joint2.py) and [shared particle branches](../../src/deloop_inkling/joint2_slider.py) |
| How does the student see both signals? | [Two-state response](joint2_history_game.py) and [token positions](joint2_positions.py) |
| What does the discriminator see? | [The Joint2 game](controller_game.py) and [the upstream critic](https://github.com/HyperGAN/particle-sliders/blob/97ce31edef25a4f62a53ad5494fbf7e6a103d6c9/packages/particle-sliders-core/src/particle_sliders/joint2.py) |
| How are frozen teacher states checked? | [Setup and controls](controller_job.py) and [gradient checks](check_controller.py) |
| How was the winner selected? | [Experiment plan](controller_trial.py), [training loop](train_controller.py) and [validation](score_controller.py) |
| What changes at inference? | [Full PLoRA](../../mini/plora.py), [standard PEFT LoRA](../../mini/standard_lora.py) and [adaptive fallback](../../mini/adaptive.py) |

We screened three feedback designs for 112 updates and continued the validation winner to update 896. The optimizer schedule had a 6,000-update horizon. **896** is the number of updates the released checkpoint actually received. The [configuration](../../mini/two_pass.json), [learning curves](../../mini/evaluation/two_pass/curves-896.csv) and [strength grid](../../mini/evaluation/two_pass/validation_grid.csv) record that distinction.

## Run the synthetic training tests

These checks use small CPU tensors. They exercise the ParticleGAN integration, gradient flow, frozen weights, bypass behavior, checkpoint loading and pass schedules. They need no model weights or archived training prompts.

Use Linux, Python 3.12, Git and `uv`. Run the following from the repository root with a fresh environment. The pinned [Inkling host](https://github.com/HyperGAN/inkling-particle-slider/tree/7d43491da7822a6ba2479bc3e2a7a4f8d81a381e) supplies the runtime source. Its own training environment pins an earlier ParticleGAN version, so we load just that source with this project’s Joint2 dependencies.

```bash
uv venv --python 3.12 .venv-research
source .venv-research/bin/activate
uv pip install --torch-backend cpu -e '.[dev,joint2]'
git init -q .venv-research/host
git -C .venv-research/host fetch --depth 1 --no-tags \
  https://github.com/HyperGAN/inkling-particle-slider.git \
  7d43491da7822a6ba2479bc3e2a7a4f8d81a381e
git -C .venv-research/host checkout -q --detach FETCH_HEAD
export PYTHONPATH="$PWD/.venv-research/host/src"
OMP_NUM_THREADS=1 python -m pytest -q
```

The [attention integration](../../src/deloop_inkling/attention.py) is the exact additional file used alongside that host. [Source verification](anima_joint2.py) checks its hash, the host, Particle Sliders Core, HyperGAN and ParticleGAN. The released inference code in `mini/` has no dependency on these training packages.

## What it takes to repeat training

The original drivers resume from a sequence of recorded experiments. They require a CUDA environment, the frozen base, captured teacher responses, prefix caches, basis construction records, initialization hashes and run manifests. Those intermediate files are outside this repository. A fresh clone can audit and rerun the benchmark. Rebuilding the entire training history would require regenerating those inputs.

[experiment_paths.py](experiment_paths.py) reads `INKLING_BASE_DIR` and `INKLING_RUNS_DIR`. Their defaults are `unbound-v3/` and `runs/` in the working directory. The original training driver also expects `METRICS` and `LIVE` for its HyperGAN reporting process. There is no training step in the demo, score audit or synthetic tests.

## Earlier approaches

- The [toy experiment](../toy-deloop/run_toy.py) uses direct PyTorch distillation at one exit. It checks the original harness on a tiny random model.
- The [early paired GAN experiment](../../PROBLEM.md) shows how a better hidden-state match could still leave a large answer gap. Files beginning with `empf_` support historical runs.
- The [single-predictor study](https://huggingface.co/ntc-ai/deloop-inkling-mini/blob/d19e2152e5a942b18d7852948385e4629b8169bc/EXPERIMENT.md) compared 896 and 1,792 updates. The [two-pass addendum](https://huggingface.co/ntc-ai/deloop-inkling-mini/blob/d19e2152e5a942b18d7852948385e4629b8169bc/ADDENDUM.md) documents the transition to two independent predictors.
