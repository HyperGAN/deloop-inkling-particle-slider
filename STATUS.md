# Release and verification

[Main comparison](README.md) · [Public model](https://huggingface.co/ntc-ai/deloop-inkling-mini) · [Evidence](docs/results.md)

The GitHub checkout includes the code, manifests and evaluation files for the [pinned model release](https://huggingface.co/ntc-ai/deloop-inkling-mini/tree/d5433af789400080d9f94b9f6e69828eaf1e6372). Hugging Face hosts the weights. The [adapter manifest](mini/plora.json) records the base revision, checkpoint identity, file size, tensor count and checksums.

## What was verified

| Check | Evidence |
| --- | --- |
| Both accuracy tables | All 18 cells were recomputed from the saved choices and AI2 answer keys. |
| Zero-strength behavior | All 600,174 next-token scores matched the unmodified model on one prompt across three depths. |
| Fast expert dispatch | The optimized path reproduced 84 option scores from the reference implementation. |
| Coverage across settings | Three prompts in each of the 18 cells gave 216 exact option scores. |
| Public download | Replaying one-pass attention-only PLoRA reproduced all 942 choices and 3,768 option scores. |
| Example questions | The one-pass student answered the thermometer and condensation questions correctly on a shared RTX A6000. |

The comparison used a single training seed. We evaluated letter choices on science questions. The evidence does not establish performance on long conversations, cached generation or images.

## Reproduce the checks

Run these commands from the repository root. The score audit requires access to the original ARC files on its first run. For local copies, pass `--parquet` as described in the [runner guide](mini/README.md).

```bash
(cd mini && sha256sum -c SHA256SUMS)
python -m pip install -r mini/requirements-audit.txt
python mini/compare_passes.py --audit
python mini/compare_passes.py --audit --panel easy
```

The standard development tests use synthetic models and the saved evidence. Install them in a fresh environment.

```bash
python -m pip install -e '.[dev]'
OMP_NUM_THREADS=1 python -m pytest -q
```

Tests requiring the research packages are skipped here. The [research setup](experiments/inkling-v3/README.md#run-the-synthetic-training-tests) runs the full suite with ParticleGAN, the pinned Inkling host and Particle Sliders Core. The tests do not require downloading the Inkling weights.

## What remains separate

The [original toy harness](experiments/toy-deloop/run_toy.py) trains a single exit projection on a tiny random model. The published Inkling result uses the model's native loop and [distributed attention and feedback branches](docs/method.md). Training also needs the original activation caches and run records. They are outside the public package.
