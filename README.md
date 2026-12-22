# deloop-inkling-mini

Inkling normally runs its middle layers three times. We trained **one Particle LoRA (PLoRA) adapter** by distillation to help it answer in fewer passes. Both PLoRA columns use that checkpoint, with learned feedback switched off or on.

| ARC-Challenge · 942 | Original | Attention-only PLoRA | Full PLoRA |
| --- | ---: | ---: | ---: |
| 1 pass | 26.2% | 62.1% | **82.0%** |
| 2 passes | 59.2% | 80.6% | **91.3%** |
| 3 passes | **94.9%** | 94.6% | 94.1% |

| ARC-Easy · 256 | Original | Attention-only PLoRA | Full PLoRA |
| --- | ---: | ---: | ---: |
| 1 pass | 30.1% | 68.8% | **86.7%** |
| 2 passes | 68.8% | 86.7% | **93.4%** |
| 3 passes | 96.5% | **98.0%** | 97.7% |

A **pass** is one trip through Inkling’s twelve middle layers. The tables show accuracy on four-choice science questions. **Bold** marks the highest score in each row.

- **Original** runs [Inkling-2-Mini-Unbound v3](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/tree/14d5c3e1ced6140d2f150feb74e4c60f65be7bf5) without the adapter.
- **Attention-only PLoRA** keeps the adapter’s 24 attention branches in layers 6–17. It disables both feedback predictors and all twelve learned feedback controls. Inkling’s own feedback still works on repeat passes.
- **Full PLoRA** runs the complete adapter. It can predict missing feedback on the first pass and adjust how much feedback each layer uses.

On ARC-Challenge, enabling learned feedback gave **187 more correct answers** in one pass, 101 more in two passes and five fewer in three. Both settings use the same strengths within each row. We trained the components together, so these results cannot tell us how well an independently trained attention-only adapter would perform.

[Get the adapter on Hugging Face](https://huggingface.co/ntc-ai/deloop-inkling-mini) · [Run it](mini/README.md) · [Check the scores](docs/results.md) · [How it works](docs/method.md)

## What does skipping a pass save?

On 64 ARC-Challenge questions, Full PLoRA took **41.27 seconds** with one pass, compared with **79.12 seconds** for original three-pass Inkling. That saved **47.8%** of scoring time on a shared RTX A6000. Two passes took **58.53 seconds** and reached 91.3% on the full 942-question set.

We timed choosing one answer per question with the model loaded. The tests use previously evaluated ARC subsets. Chat quality and generation speed remain open questions. [See the timings, exact counts and limits](docs/results.md).

## Try Full PLoRA

The 12.3 MB download contains the complete adapter. Use Python 3.12 on Linux with an NVIDIA CUDA GPU. We tested on a 48 GB RTX A6000. The first run downloads and verifies 19.6 GB of base files. The adapter needs the original model.

```bash
git clone https://github.com/HyperGAN/deloop-inkling-particle-slider.git
cd deloop-inkling-particle-slider
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r mini/requirements.txt
hf download ntc-ai/deloop-inkling-mini deloop-inkling-mini.safetensors \
  --revision a37ca1eb96de1507c30e77ee5cc56578279790a8 --local-dir mini
python mini/deloop.py
```

The example asks which instrument measures water temperature. The expected answer is `B. A thermometer`. [Ask your own question or change the pass count](mini/README.md).

## Check both tables without a GPU

From the repository root, in a Python 3.12 environment, run the following. The checker fetches the pinned ARC question files and compares the saved choices with the original answer keys. It needs no model weights.

```bash
python -m pip install -r mini/requirements-audit.txt
python mini/compare_passes.py --audit
python mini/compare_passes.py --audit --panel easy
```

[Training code and experiments](experiments/inkling-v3/README.md) · [Tests and verification](STATUS.md) · [MIT license](LICENSE) · [Third-party notices](mini/THIRD_PARTY_NOTICES.txt)
