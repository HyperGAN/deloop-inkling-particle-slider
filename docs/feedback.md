# What does learned feedback add to PLoRA?

[Model and quick start](../README.md) · [Primary results](results.md) · [Recorded choices](../mini/evaluation/passes/)

This earlier comparison switches feedback components off in the particle adapter. Its two-pass row applies the adapter on pass two only, at 0.75. The [fixed-strength comparison](results.md#how-much-does-learned-feedback-add) uses 0.5 on both passes. For the separate PEFT adapter, see the [standard LoRA comparison](results.md). On ARC-Challenge, the full one-pass adapter got 772 of 942 right. Turning off its learned feedback after training dropped that to 585. Original Inkling got 247 correct with one pass and 894 with three.

## Correct answers

| ARC-Challenge · 942 | Original | Attention-only PLoRA | Full PLoRA |
| --- | ---: | ---: | ---: |
| 1 pass | 247 / 942 | 585 / 942 | **772 / 942** |
| 2 passes | 558 / 942 | 759 / 942 | **860 / 942** |
| 3 passes | **894 / 942** | 891 / 942 | 886 / 942 |

| ARC-Easy · 256 | Original | Attention-only PLoRA | Full PLoRA |
| --- | ---: | ---: | ---: |
| 1 pass | 77 / 256 | 176 / 256 | **222 / 256** |
| 2 passes | 176 / 256 | 222 / 256 | **239 / 256** |
| 3 passes | 247 / 256 | **251 / 256** | 250 / 256 |

We trained one adapter by distillation. **Original** runs the frozen base alone. **Attention-only PLoRA** keeps all 24 query and output branches but disables the adapter’s two feedback predictors and twelve learned feedback controls at inference. **Full PLoRA** runs the same checkpoint with learned feedback enabled.

Both adapter settings use the same strengths within a row. One pass uses 0.5, two passes use 0 then 0.75, and three passes use 0.5 throughout. Moving down a column changes both depth and the strength schedule.

**This is a component removal test (an ablation).** The branches learned together. We did not train or tune a separate attention-only adapter, so these numbers cannot rank independently trained architectures.

## What did learned feedback add?

Read these changes from Attention-only PLoRA to Full PLoRA on the same questions. **Fixed** counts wrong answers that became right. **Lost** counts correct answers that became wrong. Changing from one incorrect option to another affects neither count.

| Questions | Passes | Fixed | Lost | Net correct | Percentage points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Challenge | 1 | 209 | 22 | +187 | +19.85 |
| Challenge | 2 | 122 | 21 | +101 | +10.72 |
| Challenge | 3 | 11 | 16 | −5 | −0.53 |
| Easy | 1 | 50 | 4 | +46 | +17.97 |
| Easy | 2 | 23 | 6 | +17 | +6.64 |
| Easy | 3 | 3 | 4 | −1 | −0.39 |

With one pass the full adapter predicts missing feedback and controls how strongly each layer uses it. With two passes both versions run the first pass unchanged. The second receives real signals, so the difference isolates the learned feedback controls. With three passes the initial prediction also influences the later passes. The differences at three passes were small on both sets.

[Challenge answers](../mini/evaluation/passes/pooled.csv) · [Easy answers](../mini/evaluation/passes/easy.csv) · [Counts, schedules and score hashes](../mini/evaluation/passes/scores.json)

## Did repackaging the PLoRA change the score?

The [single-file PLoRA](https://huggingface.co/ntc-ai/deloop-inkling-mini) contains the same 272 tensors as the training checkpoint. The original checkpoint, split files and single-file export produced identical one-pass scores for all 3,768 answer options on ARC-Challenge. All three scored **772/942**.

As a separate check, we bypassed learned feedback inside the full runner. On three additional prompts at each of the three depths, all 1,800,522 next-token scores matched the [attention-only runner](../mini/attention_only.py) bit for bit.

## Verify the earlier ablation

Run these commands from the repository root after [installing the audit requirements](../README.md#check-both-tables-without-a-gpu).

```bash
python mini/compare_feedback.py --audit
python mini/compare_feedback.py --audit --panel easy
```

To reproduce a cell on the GPU, use `python mini/compare_feedback.py --model attention-only --passes 1 --strict` after [downloading the PLoRA](../README.md#try-both-adapters). The older column IDs refer only to this experiment. See the [archive key](../mini/evaluation/README.md#earlier-feedback-ablation).
