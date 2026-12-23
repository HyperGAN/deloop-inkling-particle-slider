# How much did standard LoRA keep?

[Main comparison](../README.md) · [Run any cell](../mini/README.md#reproduce-any-table-cell) · [Fit the adapter](../experiments/inkling-v3/standard_lora/README.md)

At one pass the standard LoRA got **559/942** on ARC-Challenge. Attention-only PLoRA got **585/942**. PLoRA got **772/942**. Original Inkling got **247/942** at one pass and **894/942** at three.

## Correct answers

| ARC-Challenge · 942 | Original | PLoRA | Distilled | Attention-only PLoRA |
| --- | ---: | ---: | ---: | ---: |
| 1 pass | 247 / 942 | **772 / 942** | 559 / 942 | 585 / 942 |
| 2 passes | 558 / 942 | **829 / 942** | 789 / 942 | 814 / 942 |
| 3 passes | **894 / 942** | 886 / 942 | 888 / 942 | 891 / 942 |

| ARC-Easy · 256 | Original | PLoRA | Distilled | Attention-only PLoRA |
| --- | ---: | ---: | ---: | ---: |
| 1 pass | 77 / 256 | **222 / 256** | 161 / 256 | 176 / 256 |
| 2 passes | 176 / 256 | **238 / 256** | 231 / 256 | 229 / 256 |
| 3 passes | 247 / 256 | 250 / 256 | **251 / 256** | **251 / 256** |

Both PLoRA settings run at strength 0.5 on every pass. The standard LoRA runs at 1 because its weights already include the PLoRA strength. Each row compares the same questions, option order and pass count. Original always means the frozen base with no adapter.

## Which answers changed?

**ParticleGAN trained the PLoRA.** Exporting it preserved all 272 adapter tensors byte for byte. On ARC-Challenge we compared the raw training checkpoint with the downloadable PLoRA at one pass and on the earlier second-pass-only schedule. At each setting all 942 answers and all 3,768 A–D scores matched. We therefore show a single PLoRA result for the trained adapter and its export.

### Head to head at one pass on ARC-Challenge

| Left | Right | Left only | Right only | Both right | Different wrong letters | All disagreements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | PLoRA | 52 | 577 | 195 | 84 | 713 |
| Original | Distilled | 36 | 348 | 211 | 252 | 636 |
| Original | Attention-only PLoRA | 44 | 382 | 203 | 235 | 661 |
| PLoRA | Distilled | 248 | 35 | 524 | 40 | 323 |
| PLoRA | Attention-only PLoRA | 209 | 22 | 563 | 40 | 271 |
| Distilled | Attention-only PLoRA | 23 | 49 | 536 | 22 | 94 |

“Left only” and “Right only” count questions that just one of the two methods answered correctly. Both methods can also miss the question and choose different letters. The last column includes those cases. For example, PLoRA and Distilled disagreed on 323 answers. PLoRA alone was right on 248 of those and Distilled alone was right on 35. They chose different wrong answers on the other 40.

Attention-only PLoRA and Distilled made the same choice on 848 questions. Of the 94 disagreements, 49 went to attention-only PLoRA, 23 to Distilled and 22 to neither. Their predictions can differ even though both methods leave the base feedback path alone.

### Which questions did only one method get right?

| Panel | Passes | Original | PLoRA | Distilled | Attention-only PLoRA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Challenge | 1 | 28 | 198 | 4 | 2 |
| Challenge | 2 | 7 | 42 | 1 | 3 |
| Challenge | 3 | 7 | 3 | 1 | 1 |
| Easy | 1 | 9 | 49 | 1 | 1 |
| Easy | 2 | 3 | 8 | 2 | 0 |
| Easy | 3 | 0 | 2 | 0 | 0 |

Each cell counts questions where the other **three** methods were wrong. On one-pass Challenge all four were right on 185 questions and all four were wrong on 105. A pairwise win may also be shared by a third method, which is why the counts differ from the previous table.

### From PLoRA to Distilled at every depth

Read from PLoRA to the standard LoRA. **Fixed** counts wrong answers that became right. **Lost** counts correct answers that became wrong. **Same answer** includes questions where both chose the same wrong option. Points are percentage points of accuracy.

| Questions | Passes | Fixed | Lost | Net | Points | Same answer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Challenge | 1 | 35 | 248 | −213 | −22.61 | 619/942 |
| Challenge | 2 | 33 | 73 | −40 | −4.25 | 827/942 |
| Challenge | 3 | 16 | 14 | +2 | +0.21 | 911/942 |
| Easy | 1 | 5 | 66 | −61 | −23.83 | 175/256 |
| Easy | 2 | 7 | 14 | −7 | −2.73 | 232/256 |
| Easy | 3 | 3 | 2 | +1 | +0.39 | 251/256 |

At one pass on ARC-Challenge, PLoRA gained 525 correct answers over the original model. The standard LoRA gained 312. That is 59.4% of the net gain. Of the 942 answers, 619 stayed the same. The gain ratio and the fraction of identical answers measure different things.

At two passes the LoRA kept 231 of the 271 net extra correct answers on Challenge. At three passes on Challenge, both adapters scored below the original, so a retention percentage would be misleading. LoRA got two more right than PLoRA on Challenge and one more on Easy. The small margins on these samples do not establish a general advantage.

## How much does learned feedback add?

The attention-only setting keeps the particle routing for all 24 query and output projections. It turns off the two predictors and twelve learned feedback controls. Inkling’s own feedback still works. We trained these components together, so this test measures the effect of removing feedback from the trained PLoRA.

| Panel | Passes | PLoRA wins | Attention-only wins | Net from feedback | Points | Changed letters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Challenge | 1 | 209 | 22 | +187 | +19.85 | 271 |
| Challenge | 2 | 52 | 37 | +15 | +1.59 | 98 |
| Challenge | 3 | 11 | 16 | −5 | −0.53 | 29 |
| Easy | 1 | 50 | 4 | +46 | +17.97 | 62 |
| Easy | 2 | 14 | 5 | +9 | +3.52 | 21 |
| Easy | 3 | 3 | 4 | −1 | −0.39 | 7 |

A win means the other member of the pair got that question wrong. On Challenge at one pass, turning on PLoRA’s feedback fixed 209 answers and lost 22. At two passes it changed the net score by **+15**. At three passes attention-only PLoRA got five more right. These comparisons keep strength at 0.5 throughout. The separate second-pass-only test below uses real first-pass signals and skips the learned predictors.

## Did the conversion preserve the effect?

At one pass on the 247-question ARC-Challenge validation set, Original got **63** right, PLoRA **201**, Distilled **146** and attention-only PLoRA **157**. The LoRA kept 83 of 138 extra correct answers, or **60.1%** of the gain. It **missed** the reference check of keeping the gain within 25% of PLoRA’s. That range was 167–235 correct. We fixed the rule before scoring and used no test answers to select the conversion.

We adapted the [Particle Sliders text check](https://github.com/HyperGAN/particle-sliders/blob/d1fa0e279c994fff4e25a474d5ebd49af0eff2a6/packages/particle-sliders-vibe/src/particle_sliders_vibe/text_distill.py#L142-L184) to four-choice accuracy. The metric here is the change in correct answers, with no style judge. A separate diagnostic on 32 validation prompts gave **0.145% mean relative squared error** on projection outputs. This compares only the adapter corrections on inputs collected from the full PLoRA. When the LoRA runs by itself, the hidden states reaching those projections can change.

### Where did the one-pass gap come from?

We kept the new LoRA fixed and restored only PLoRA’s feedback predictors and learned feedback controls. We set all 24 original attention updates to zero. This diagnostic needs **both** adapters.

On Challenge, restoring feedback changed the standalone LoRA score from **559 to 767 of 942** (81.4%). It fixed 241 answers and lost 33. The original full PLoRA got 772. Restoring this path closed **208/213 (97.7%)** of the net gap with no change to the LoRA matrices. Compared with PLoRA, the combined run chose the same answer on 916 questions, fixed 8 and lost 13.

Both feedback signals here were predicted from the current prompt. The control never read a three-pass teacher state. This points to missing feedback as the main source of the one-pass loss for this conversion. The experiment cannot determine how well a different LoRA trained end to end would perform.

## What if we use only the second pass?

| Two passes | When applied | PLoRA | Distilled | Attention-only PLoRA |
| --- | ---: | ---: | ---: | ---: |
| ARC-Challenge | Both passes | 829/942 · 88.0% | 789/942 · 83.8% | 814/942 · 86.4% |
| ARC-Challenge | Second only | 860/942 · 91.3% | 715/942 · 75.9% | 759/942 · 80.6% |
| ARC-Easy | Both passes | 238/256 · 93.0% | 231/256 · 90.2% | 229/256 · 89.5% |
| ARC-Easy | Second only | 239/256 · 93.4% | 209/256 · 81.6% | 222/256 · 86.7% |

On Challenge, switching to the second pass only gained 31 correct answers for PLoRA, lost 74 for Distilled and lost 55 for attention-only PLoRA. These tests reused the original adapter files.

In the **Both passes** rows, strength stays fixed at 0.5 for both PLoRA variants and 1 for standard LoRA. In the **Second only** rows, pass one runs unmodified. Pass two uses 0.75 for PLoRA or 1.5 for LoRA because the LoRA matrices already include the 0.5 source strength. The schedule changes both the timing and the amount of correction.

## How long did scoring take?

| Time for 64 questions | Original | PLoRA | Distilled |
| --- | ---: | ---: | ---: |
| 1 pass | 68.48 s | 72.54 s | 70.52 s |
| 2 passes | 106.67 s | 110.49 s | 105.02 s |
| 3 passes | 143.87 s | 149.21 s | 144.67 s |

We timed the first three columns at all three depths on the same 64 ARC-Challenge questions, one at a time, on a shared NVIDIA RTX A6000. Each setting ran a warmup. We rotated the order within each group and synchronized the GPU before and after scoring. The measured time includes transferring the encoded prompt and reading the four option scores. It excludes loading, adapter setup, tokenization and free-text generation. All 576 answers matched the accuracy study. We added attention-only PLoRA after this timing study and did not include it in the timing totals. Hardware load can affect these times. Small differences in a single run are inconclusive.

[Challenge choices](../mini/evaluation/comparison/pooled.csv) · [Easy choices](../mini/evaluation/comparison/easy.csv) · [Validation](../mini/evaluation/comparison/validation.csv) · [Scores and hashes](../mini/evaluation/comparison/scores.json) · [Unique answers](../mini/evaluation/comparison/unique.csv) · [ParticleGAN checkpoint comparison](../mini/evaluation/comparison/training_export.json)

[Timing samples](../mini/evaluation/standard_lora/timing.json) · [Reconstruction errors](../mini/evaluation/standard_lora/distillation.json) · [Restored feedback control](../mini/evaluation/standard_lora/feedback_control.json)

## When the model is unsure

For multiple-choice questions, the PLoRA runner can try the scheduled two-pass setting and ask the original three-pass model to answer again if the leading two options are close. We chose thresholds from the validation set. The numbers 20 and 30 name validation percentiles. The actual fallback rate varies by question set.

| Rule | ARC-Challenge | Fallbacks | ARC-Easy | Fallbacks |
| --- | ---: | ---: | ---: | ---: |
| Scheduled two-pass PLoRA | 860/942 · 91.3% | 0 | 239/256 · 93.4% | 0 |
| `--adaptive 20` | 884/942 · 93.8% | 179 | 245/256 · 95.7% | 41 |
| `--adaptive 30` | 888/942 · 94.3% | 263 | Unmeasured | — |

The **Adaptive 30** score of 94.3% includes 263 extra teacher calls. Three-pass standard LoRA also got 888/942, using three passes on every question with no fallback. The two runs chose different answers on 28 questions. A fallback can take longer than starting with the teacher. That is why adaptive scores appear separately. [Thresholds and selection rules](../mini/evaluation/mini/selection.json) · [Recorded adaptive scores](../mini/evaluation/mini/scores.json)

## What this benchmark can tell us

- We used four-option subsets of [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453). The answer is the highest-scoring next letter A–D. The subsets and format differ from a full public leaderboard evaluation.
- Both distillations used the same 896 ARC-Challenge training questions without answer keys. We checked for overlap with the evaluation prompts by ID and normalized question text. The pooled 942-question Challenge panel had appeared in earlier comparisons. Easy is a 256-question sample from the same benchmark family. The base model’s pretraining overlap is unknown.
- We reused archived predictions and option-score hashes for Original and PLoRA where their schedules matched. For fixed-strength PLoRA at two passes on Easy and all standard LoRA settings we collected new predictions. The older two-pass Challenge measurement at 0.5 on each pass is `separate-constant`. For attention-only PLoRA the two fixed-strength two-pass results and one-pass validation were newly measured. The other settings reuse archived answers.
- The 0.5 source setting was the published one-pass reference. The older validation-selected strength 0.4375 got 759/942 on Challenge. The standard LoRA was fitted once at 0.5. We did not search for a better scale on these test questions.
- We used one original training seed and one answer format. These numbers cannot establish chat quality, factual reliability in other domains, performance on long prompts or generation speed.

[Recount the answers](../README.md#check-both-tables-without-a-gpu) · [Earlier feedback ablation](feedback.md) · [Verification checks](../STATUS.md)
