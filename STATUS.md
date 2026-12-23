# Release and verification

[Main comparison](README.md) · [Public weights](https://huggingface.co/ntc-ai/deloop-inkling-mini/tree/d19e2152e5a942b18d7852948385e4629b8169bc) · [Results](docs/results.md)

## Two adapters and one frozen base

The [PLoRA](mini/plora.json) uses the existing 896-update training checkpoint. We fitted a separate [standard LoRA](mini/evaluation/standard_lora/distillation.json) from its activations with the [Particle Sliders text fitter](https://github.com/HyperGAN/particle-sliders/blob/d1fa0e279c994fff4e25a474d5ebd49af0eff2a6/packages/particle-sliders-vibe/src/particle_sliders_vibe/text_distill.py#L33-L107). **The standard LoRA is experimental.** On the separate validation set it retained 60.1% of PLoRA’s one-pass gain over the base. That fell short of the 75% minimum we set before scoring.

The [primary table](README.md) compares original Inkling, complete PLoRA, its standard LoRA distillation and attention-only PLoRA. Both adapters stay at fixed strength across passes. The [second-pass-only schedule](docs/results.md#what-if-we-use-only-the-second-pass) and [earlier feedback ablation](docs/feedback.md) are separate experiments.

## What was checked

| Check | Evidence |
| --- | --- |
| Model identity | The loader verified all seven [base files](mini/joint2.json), including the v3 weight shard, against SHA-256 digests. |
| Calibration | All 896 prompt IDs were recovered from ARC train. The collector excluded answer keys and checked for overlap by ID and normalized text. |
| Conversion | The fitter used all 24 branches. All 24 down-projections changed and all 24 up-projections match the source byte for byte. The file contains exactly 48 standard FP32 factors. |
| Disabled PEFT | All 600,174 next-token logits on one probe across three depths matched original Inkling exactly. |
| Active PEFT | All 800,232 logits on the probe across three fixed depths and the separate late-only schedule matched direct matrix application. The optimized expert dispatch matched those logits as well. |
| Independence | The PEFT accuracy run used a separate folder with no PLoRA code or weights. It loaded no ParticleGAN or Particle Sliders package. |
| ParticleGAN export | All 272 source tensors, 942 one-pass answers and 3,768 option scores matched the exported PLoRA. [Evidence](mini/evaluation/comparison/training_export.json) |
| Scoring | The [audit](mini/compare_passes.py) checks the archived choices, paired counts and controls against the pinned answer keys. There are 24 fixed test cells, six late-only cells and four one-pass validation cells. |
| Timing | The native runtime reproduced all 576 choices for the first three methods on the 64-question timing sample. |
| Answer changes | All six pairs and [questions where only one method was right](mini/evaluation/comparison/unique.csv) were counted separately for each schedule and panel. |
| Feedback diagnostic | Adding the source feedback to the frozen LoRA changed the one-pass Challenge score from 559 to 767. This requires both files. |

[Recorded choices](mini/evaluation/README.md) · [Conversion code](experiments/inkling-v3/standard_lora/README.md) · [Original PLoRA export checks](docs/feedback.md#did-repackaging-the-plora-change-the-score)

## Reproduce the checks

Run these commands from the repository root. The score audit requires access to the original ARC files on its first run. For local copies, pass `--parquet` as described in the [runner guide](mini/README.md).

```bash
(cd mini && sha256sum -c SHA256SUMS)
python -m pip install -r mini/requirements-audit.txt
python mini/compare_passes.py --audit
python mini/compare_passes.py --audit --panel easy
python mini/compare_passes.py --audit --panel validation
```

The standard development tests use synthetic models and the saved evidence. Install them in a fresh environment.

```bash
python -m pip install -e '.[dev]'
OMP_NUM_THREADS=1 python -m pytest -q
```

Tests requiring the research packages are skipped here. The [research setup](experiments/inkling-v3/README.md#run-the-synthetic-training-tests) runs the full suite with ParticleGAN, the pinned Inkling host and Particle Sliders Core. The tests use tiny fixtures and do not require downloading the Inkling weights. The PEFT loader tests run on Python 3.11 or newer.

## What remains separate

The [original toy harness](experiments/toy-deloop/run_toy.py) trains a single exit projection on a tiny random model. The published Inkling result uses the model's native loop and [distributed attention and feedback branches](docs/method.md). Repeating the original ParticleGAN training needs the original activation caches and run records. The [standard LoRA fit](experiments/inkling-v3/standard_lora/README.md) can be repeated from the public PLoRA and the pinned ARC files.
