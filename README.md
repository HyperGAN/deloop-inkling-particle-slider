# deloop-inkling-mini

Inkling is a language model that normally runs its twelve middle layers three times. We used ParticleGAN to train a **Particle LoRA (PLoRA)** adapter to help it answer in one pass. Then we distilled that adapter into a **standard LoRA** you can load with Hugging Face PEFT.

| ARC-Challenge · 942 | Original | PLoRA | Distilled | Attention-only PLoRA |
| --- | ---: | ---: | ---: | ---: |
| 1 pass | 26.2% | **82.0%** | 59.3% | 62.1% |
| 2 passes | 59.2% | **88.0%** | 83.8% | 86.4% |
| 3 passes | **94.9%** | 94.1% | 94.3% | 94.6% |

| ARC-Easy · 256 | Original | PLoRA | Distilled | Attention-only PLoRA |
| --- | ---: | ---: | ---: | ---: |
| 1 pass | 30.1% | **86.7%** | 62.9% | 68.8% |
| 2 passes | 68.8% | **93.0%** | 90.2% | 89.5% |
| 3 passes | 96.5% | 97.7% | **98.0%** | **98.0%** |

Each row compares four ways of answering the same multiple-choice science questions. **Bold** marks the highest accuracy in that row.

On ARC-Challenge, the standard LoRA kept **59.4% of PLoRA’s one-pass gain** over original Inkling (312 of 525 net extra correct answers). At two passes it kept **85.2%**. Original Inkling led at three.

- **Original** is [Inkling-2-Mini-Unbound v3](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/tree/14d5c3e1ced6140d2f150feb74e4c60f65be7bf5) with no adapter.
- **PLoRA** uses the complete 12.3 MB particle adapter. It predicts two missing feedback signals and adjusts attention and feedback in all twelve repeating layers.
- **Distilled** is the 8.26 MB standard LoRA. It runs without particle code or predicted feedback.
- **Attention-only PLoRA** uses the same PLoRA file with its learned feedback turned off. It keeps all 24 particle-routed attention updates and Inkling’s own feedback on repeat passes.

Both PLoRA settings run at strength 0.5 on every pass. The standard LoRA runs at 1 because its weights already include the PLoRA strength. The earlier **91.3%** two-pass PLoRA score used a different schedule, with the adapter active only on the second pass at 0.75.

**Why the one-pass gap?** On Challenge, the LoRA got **559/942**, compared with **772/942** for PLoRA. Keeping the LoRA fixed and restoring just PLoRA’s learned feedback raised that to **767/942**. This diagnostic requires both adapters.

**Which answers changed?** The ParticleGAN training checkpoint and the exported PLoRA gave identical answers on all 942 one-pass Challenge questions. PLoRA and Distilled disagreed on 323. PLoRA got **248** of those right, Distilled got **35** right and both missed **40**. Attention-only PLoRA answered two questions that all three other methods missed.

**The standard LoRA is experimental.** On the separate validation set it retained 60.1% of PLoRA’s one-pass gain over the base. That fell short of the 75% minimum we set before scoring.

[Download both adapters](https://huggingface.co/ntc-ai/deloop-inkling-mini) · [Run them](mini/README.md) · [Counts and timings](docs/results.md) · [How the two distillations work](docs/method.md)

## Try both adapters

Use Python 3.12 on Linux with an NVIDIA CUDA GPU. We tested on a 48 GB RTX A6000. The first run downloads and verifies 19.6 GB of base files. The examples score one four-choice question.

```bash
git clone https://github.com/HyperGAN/deloop-inkling-particle-slider.git
cd deloop-inkling-particle-slider
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r mini/requirements.txt
hf download ntc-ai/deloop-inkling-mini deloop-inkling-mini.safetensors \
  standard-lora/adapter_config.json standard-lora/adapter_model.safetensors \
  --revision d19e2152e5a942b18d7852948385e4629b8169bc --local-dir mini
python mini/deloop.py --original --passes 1
python mini/deloop.py --plora --passes 1
python mini/deloop.py --lora --passes 1
python mini/deloop.py --attention-only --passes 1
```

The four demos run in table order. With both adapters downloaded, `python mini/verify_lora.py` checks the weights on CPU. [Change the pass count, ask your own question or load PEFT directly](mini/README.md).

## Check both tables without a GPU

In a Python 3.12 environment at the repository root, the checker fetches the pinned ARC files and reads the saved choices. No weights are needed.

```bash
python -m pip install -r mini/requirements-audit.txt
python mini/compare_passes.py --audit
python mini/compare_passes.py --audit --panel easy
python mini/compare_passes.py --audit --panel validation
python mini/compare_passes.py --audit --differences changes.csv
```

The optional `changes.csv` lists disagreements with the question, answer key, each prediction and who got it right. [See question IDs where only one method was right](mini/evaluation/comparison/unique.csv).

[Training](experiments/inkling-v3/README.md) · [LoRA conversion](experiments/inkling-v3/standard_lora/README.md) · [Verification](STATUS.md) · [MIT license](LICENSE) · [Third-party notices](mini/THIRD_PARTY_NOTICES.txt)
