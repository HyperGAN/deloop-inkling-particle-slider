# deloop-inkling-mini

| ARC-Challenge · 942 | Original | PLoRA | Distilled |
| --- | ---: | ---: | ---: |
| 1 pass | 26.2% | 62.1% | **82.0%** |
| 2 passes | 59.2% | 80.6% | **91.3%** |
| 3 passes | **94.9%** | 94.6% | 94.1% |

| ARC-Easy · 256 | Original | PLoRA | Distilled |
| --- | ---: | ---: | ---: |
| 1 pass | 30.1% | 68.8% | **86.7%** |
| 2 passes | 68.8% | 86.7% | **93.4%** |
| 3 passes | 96.5% | **98.0%** | 97.7% |

[Get the adapter on Hugging Face](https://huggingface.co/ntc-ai/deloop-inkling-mini) · [Run it](mini/README.md) · [Check the scores](docs/results.md) · [How it works](docs/method.md)

[Inkling-2-Mini-Unbound v3](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/tree/14d5c3e1ced6140d2f150feb74e4c60f65be7bf5) normally runs its twelve middle layers **three times**. Each trip is one pass. We trained a **12.3 MB adapter** to predict the feedback Inkling would lose by skipping the repeats.

The tables show accuracy on four-choice science questions. Read across a row to compare the same amount of looping. **Bold** marks the highest score in that row.

- **Original** runs Inkling with the adapter off.
- **PLoRA** enables only the Particle LoRA branches that adjust attention in layers 6–17.
- **Distilled** enables the full adapter, including its feedback predictors and controls.

The last two columns use **one checkpoint**. At one pass on ARC-Challenge, enabling learned feedback fixed 209 answers and lost 22, a net gain of **187**. At two passes the gain was 101. At three passes the full adapter got five fewer right than attention alone.

## What does skipping a pass save?

On 64 ARC-Challenge questions, the one-pass student took **41.27 seconds**, compared with **79.12 seconds** for original three-pass Inkling. That saved **47.8%** of scoring time on a shared RTX A6000. Two passes took **58.53 seconds** and reached 91.3% on the full 942-question set.

We timed choosing one answer per question with the model loaded. The tests use previously evaluated ARC subsets. Chat quality and generation speed remain open questions. [See the timings, exact counts and limits](docs/results.md).

## Try the distilled model

Use Python 3.12 on Linux with an NVIDIA CUDA GPU. We tested on a 48 GB RTX A6000. The first run downloads and verifies 19.6 GB of base files. The adapter needs the original model.

```bash
git clone https://github.com/HyperGAN/deloop-inkling-particle-slider.git
cd deloop-inkling-particle-slider
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r mini/requirements.txt
hf download ntc-ai/deloop-inkling-mini deloop-inkling-mini.safetensors \
  --revision d5433af789400080d9f94b9f6e69828eaf1e6372 --local-dir mini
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
