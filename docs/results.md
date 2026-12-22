# What changes with each pass?

[Model and quick start](../README.md) · [Run the comparison](../mini/README.md#reproduce-any-table-cell) · [Recorded choices](../mini/evaluation/passes/)

**What does learned feedback contribute to the same PLoRA checkpoint?** On ARC-Challenge, the full one-pass adapter got 772 of 942 right. Turning off its learned feedback after training dropped that to 585. Original Inkling got 247 correct with one pass and 894 with three.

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

## Did exporting the adapter change the score?

The [download](https://huggingface.co/ntc-ai/deloop-inkling-mini) contains the same 272 tensors as the training checkpoint. The original checkpoint, split files and single-file export produced identical one-pass scores for all 3,768 answer options on ARC-Challenge. All three scored **772/942**.

As a separate check, we bypassed learned feedback inside the full runner. On three additional prompts at each of the three depths, all 1,800,522 next-token scores matched the [attention-only runner](../mini/attention_only.py) bit for bit.

## How long did scoring take?

We scored 64 evenly spaced ARC-Challenge questions, one at a time, on a shared NVIDIA RTX A6000. All four configurations ran on every question. We warmed them up, rotated their order and synchronized the GPU around each measurement.

| Configuration | Total | Median per question | 95th percentile |
| --- | ---: | ---: | ---: |
| Original, 1 pass | 37.91 s | 0.60 s | 0.64 s |
| Full PLoRA, 1 pass | 41.27 s | 0.64 s | 0.70 s |
| Full PLoRA, 2 passes | 58.53 s | 0.92 s | 0.98 s |
| Original, 3 passes | 79.12 s | 1.24 s | 1.32 s |

One pass with Full PLoRA saved **47.8%** of the teacher’s total time. Two saved **26.0%**. The timing includes transferring the encoded prompt and returning the option scores. It excludes model loading, tokenization and writing a free-text response. We did not time the attention-only column in this comparison. [Individual timings](../mini/evaluation/mini/timing.json)

## When the model is unsure

For multiple-choice questions, the runner can try two passes and ask the original three-pass model to answer again if the leading two options are close. We chose thresholds from the validation set. The numbers 20 and 30 name validation percentiles. The actual fallback rate varies by question set.

| Rule | ARC-Challenge | Fallbacks | ARC-Easy | Fallbacks |
| --- | ---: | ---: | ---: | ---: |
| Fixed two-pass student | 860/942 · 91.3% | 0 | 239/256 · 93.4% | 0 |
| `--adaptive 20` | 884/942 · 93.8% | 179 | 245/256 · 95.7% | 41 |
| `--adaptive 30` | 888/942 · 94.3% | 263 | Unmeasured | — |

The **94.3%** result includes 263 extra teacher calls. A fallback can take longer than starting with the teacher. That is why adaptive scores appear separately. [Thresholds and selection rules](../mini/evaluation/mini/selection.json) · [Recorded adaptive scores](../mini/evaluation/mini/scores.json)

## What the benchmark can tell us

- We used four-option subsets of [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453). Every model saw the same prompt and option order. The answer is whichever next letter A–D received the highest score.
- Training used 896 other ARC-Challenge questions without answer keys. The 942 evaluation questions had been used in earlier comparisons. The 256 Easy questions are a separate sample from the same benchmark family. The base model’s pretraining overlap is unknown.
- The comparison reused 11 existing measurements. We fixed the strengths before running the six attention-only tests and the full three-pass Easy test, then saved all seven sets of predictions before scoring them.
- One-pass strength 0.5 was a prespecified comparison. The validation winner at 0.4375 got 759/942 on Challenge. We used the [validation grid](../mini/evaluation/two_pass/validation_grid.csv) for two passes.
- These results measure one training seed and one answer format. They do not establish general chat ability, the quality of explanations or the speed of long-form generation.

[Audit both tables on a CPU](../README.md#check-both-tables-without-a-gpu) · [Verification checks](../STATUS.md)
