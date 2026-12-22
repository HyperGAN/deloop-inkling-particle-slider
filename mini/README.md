# Run deloop-inkling-mini

[Main comparison](../README.md) · [Results](../docs/results.md) · [How the adapter works](../docs/method.md)

Run the commands below from the **root of the GitHub checkout**. The [setup commands](../README.md#try-full-plora) install the GPU runtime and download one adapter. The scripts and recorded answers here match the [pinned Hugging Face release](https://huggingface.co/ntc-ai/deloop-inkling-mini/tree/a37ca1eb96de1507c30e77ee5cc56578279790a8). The weights stay on Hugging Face.

## Ask a question

```bash
python mini/deloop.py \
  --question "What process turns water vapor into liquid water?" \
  --options "Evaporation" "Condensation" "Sublimation" "Melting"
```

Inkling scores the four next letters A through D. For a short free-text example, use `python mini/deloop.py --prompt "What is photosynthesis?"`. This mode uses greedy decoding. Text can repeat or be wrong. The original base is unfiltered and may produce unsafe content.

To reuse a local copy of the pinned base, add `--base /path/to/unbound-v3`. The [loader](inkling_deloop.py) verifies the seven base files listed in [joint2.json](joint2.json). Use `--device cuda:1` to select another visible GPU.

## Choose a pass count

Each row gives the arguments for `python mini/deloop.py`. The demo runs Full PLoRA at one and two passes. At three passes it defaults to the original teacher.

| Setting | Arguments | What happens |
| --- | --- | --- |
| Original, 1 pass | `--strengths 0` | No feedback or adapter |
| Full PLoRA, 1 pass | None | Predict feedback at strength 0.5 |
| Original, 2 passes | `--strengths 0 0` | Use the first pass’s real feedback |
| Full PLoRA, 2 passes | `--passes 2` | Apply the adapter on pass two at 0.75 |
| Original, 3 passes | `--passes 3` | Use Inkling’s default loop |
| Full PLoRA, 3 passes | `--strengths 0.5 0.5 0.5` | Apply the adapter on all three passes |

For four-choice questions, `--adaptive 20` tries the two-pass student first. If the top two answer scores are close, the runner calls the original three-pass model. This can cost more time on individual questions. [Adaptive results](../docs/results.md#when-the-model-is-unsure) appear separately from the fixed-pass tables.

## Reproduce any table cell

Both PLoRA settings load the same file. The attention-only setting switches off the learned feedback components after training. These commands run each column on the same three questions.

```bash
python mini/compare_passes.py --model original --passes 1 --limit 3
python mini/compare_passes.py --model attention-only --passes 1 --limit 3
python mini/compare_passes.py --model full-plora --passes 1 --limit 3
```

Older scripts still work. The legacy selector `--model plora` runs Attention-only PLoRA and `--model distilled` runs Full PLoRA. The runner prints a notice for either alias. Use the explicit names above in new scripts.

Change `--passes` to 2 or 3, or add `--panel easy`. Remove `--limit 3` to run the full set. A complete run with `--strict` checks every choice and the hash of all four option scores for every question. Hardware or library differences can affect exact equality.

```bash
python mini/compare_passes.py --model attention-only --passes 1 --strict
```

If you already have the pinned ARC file, add `--parquet /path/to/test.parquet`. To check the saved choices without running Inkling, use the [CPU-only audit](../README.md#check-both-tables-without-a-gpu).

## Use the adapter in Python

Start Python in the `mini` directory. One context manages the hooks on one model. Exiting the block removes the hooks and restores the original pass count.

```python
import torch
import inkling_deloop as ink
import plora

model, tokenizer = ink.load_base()
state = plora.load_adapter(model)
question = "Which instrument measures water temperature?"
choices = ["A ruler", "A thermometer", "A balance", "A clock"]

with torch.no_grad(), plora.configured(model, state, [0.5]):
    letter, scores = ink.answer(model, tokenizer, question, choices)
print(letter, scores)
```

This runs Full PLoRA. For Attention-only PLoRA, import `attention_only` and use `attention_only.configured(model, state, [0.5])`. A static LoRA merge loses the per-token routing that makes this adapter work.

## Files

- [deloop.py](deloop.py) runs the example. [plora.py](plora.py) adds the complete adapter and [attention_only.py](attention_only.py) isolates its query and output branches.
- [plora.json](plora.json) identifies the 12.3 MB checkpoint. The adapter and base weights are verified as they load.
- [compare_passes.py](compare_passes.py) checks the [recorded comparisons](evaluation/passes/). The earlier `evaluate_arc.py` and `evaluate_two_pass.py` also support historical models. Those models have [separate weight files](https://huggingface.co/ntc-ai/deloop-inkling-mini/tree/a37ca1eb96de1507c30e77ee5cc56578279790a8).
- [SHA256SUMS](SHA256SUMS) lists the files copied from Hugging Face. Run `(cd mini && sha256sum -c SHA256SUMS)` from the checkout root to check them.
