# Run deloop-inkling-mini

[Main comparison](../README.md) · [Results](../docs/results.md) · [How it works](../docs/method.md) · [Fit a new LoRA](../experiments/inkling-v3/standard_lora/README.md)

Run these commands from the **root of the GitHub checkout** after [setup](../README.md#try-both-adapters). The [pinned Hugging Face release](https://huggingface.co/ntc-ai/deloop-inkling-mini/tree/d19e2152e5a942b18d7852948385e4629b8169bc) hosts the weights. Each run uses one model configuration. Do not stack the two adapters.

## Verify both downloads

Run `python mini/verify_lora.py` with the two adapters on disk. It checks the weights against their manifests, confirms all 24 new down-projections differ from their sources and checks the 24 retained up-projections byte for byte. It needs no GPU or base weights.

## Choose a pass count

Distilled runs just the standard PEFT LoRA. Attention-only PLoRA uses the particle weights with learned feedback disabled. Each cell shows arguments for `python mini/deloop.py` that reproduce the settings in the primary tables. A pass repeats layers 6 through 17. Inkling’s first six and last six layers always run once.

| Pass count | Original | PLoRA | Distilled | Attention-only PLoRA |
| --- | --- | --- | --- | --- |
| 1 | `--original --passes 1` | `--plora --passes 1` | `--lora --passes 1` | `--attention-only --passes 1` |
| 2 | `--original --passes 2` | `--plora --passes 2` | `--lora --passes 2` | `--attention-only --passes 2` |
| 3 | `--original --passes 3` | `--plora --passes 3` | `--lora --passes 3` | `--attention-only --passes 3` |

For compatibility, `deloop.py` alone runs one-pass PLoRA. With **no model flag**, `--passes 2` selects the earlier scheduled PLoRA run at 0 then 0.75. `--passes 3` selects original Inkling. Use the explicit model flags above for the fixed comparison.

## Ask a question

```bash
python mini/deloop.py --lora --passes 1 \
  --question "What process turns water vapor into liquid water?" \
  --options "Evaporation" "Condensation" "Sublimation" "Melting"
```

Inkling picks the highest-scoring next letter A through D. For a short greedy completion, try `python mini/deloop.py --lora --prompt "What is photosynthesis?"`. The comparison measures four-choice answers. Free text can repeat or be incorrect. The base is unfiltered and may produce unsafe content.

To reuse a local copy, add `--base /path/to/unbound-v3`. The [loader](inkling_deloop.py) verifies seven files from [joint2.json](joint2.json). Use `--device cuda:1` to select another visible GPU. `--lora PATH` can point to a separate copy of the published `standard-lora` folder.

## Reproduce any table cell

The four commands below run the first three ARC-Challenge questions at one pass. Change `--passes` to 2 or 3, or add `--panel easy`. Remove `--limit 3` for the entire set.

```bash
python mini/compare_passes.py --model original --passes 1 --limit 3
python mini/compare_passes.py --model full-plora --passes 1 --limit 3
python mini/compare_passes.py --model distilled-lora --passes 1 --limit 3
python mini/compare_passes.py --model attention-only --passes 1 --limit 3
```

A full replay with `--strict` checks every answer and a hash of all four option scores per question. Hardware or library differences can affect exact equality. Use `--panel validation` at one pass for the validation check. If you have a pinned ARC file, add `--parquet /path/to/test.parquet`. For a quick check with no weights, [audit the saved answers](../README.md#check-both-tables-without-a-gpu).

```bash
python mini/compare_passes.py --model distilled-lora --passes 1 --strict
python mini/compare_passes.py --model full-plora --passes 2 --late-only
python mini/compare_passes.py --model distilled-lora --passes 2 --late-only
```

The last two commands test the separate schedule. Both adapters are off on pass one. Pass two uses PLoRA at 0.75 or LoRA at 1.5. The latter requires changing PEFT scales between passes. The primary LoRA comparison always leaves PEFT at its default scale.

To review the disagreements locally, run `python mini/compare_passes.py --audit --differences changes.csv`. Each row shows a question, the answer key, all four predictions and the methods that got it right. For just the IDs, see [questions only one method answered correctly](evaluation/comparison/unique.csv).

Use `compare_feedback.py` for the [earlier schedule](../docs/feedback.md) and `compare_passes.py` for the current four-way comparison. [Adaptive fallback](../docs/results.md#when-the-model-is-unsure) is also separate. With `deloop.py --adaptive 20`, close calls can trigger a second run of the complete three-pass teacher.

## Load standard LoRA with PEFT

Use a fresh process in the `mini` directory. The two standard files are `standard-lora/adapter_config.json` and `standard-lora/adapter_model.safetensors`. This example does not import the particle runner or read its weights. It uses the verified **Inkling text tower**, which has the layer names in the PEFT configuration. Loading the multimodal wrapper directly changes the model paths.

```python
import torch
from peft import PeftModel
import inkling_deloop as ink

base, tok = ink.load_base()
model = PeftModel.from_pretrained(base, "standard-lora").eval().requires_grad_(False)
question = "Which instrument measures water temperature?"
choices = ["A ruler", "A thermometer", "A balance", "A clock"]
with torch.no_grad(), ink.configured(base, passes=1, strength=0):
    print(ink.answer(model, tok, question, choices))
```

Here `strength=0` disables the older particle integration in the base helper. PEFT still applies its ordinary LoRA at strength 1. The [CLI loader](standard_lora.py) also checks the two hashes, the rank, all 24 module names and the loaded tensors.

## Load the full PLoRA in Python

Start with a fresh base so PEFT is absent. The particle runner installs its hooks for the duration of the context and restores the original pass count afterwards.

```python
import torch
import inkling_deloop as ink
import plora

model, tok = ink.load_base()
state = plora.load_adapter(model)
with torch.no_grad(), plora.configured(model, state, [0.5]):
    print(ink.answer(model, tok, "Which instrument measures water temperature?",
                     ["A ruler", "A thermometer", "A balance", "A clock"]))
```

[Source manifest](plora.json) · [Conversion manifest](evaluation/standard_lora/distillation.json) · [Prediction files](evaluation/README.md) · [Checksums](SHA256SUMS)
