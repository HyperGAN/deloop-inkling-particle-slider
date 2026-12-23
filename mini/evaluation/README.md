# Reading the comparison

[Main tables](../../README.md) · [Answer changes](../../docs/results.md#which-answers-changed) · [How to reproduce](../README.md#reproduce-any-table-cell)

The [four-way scores](comparison/scores.json) and choice files use these names. A number at the end of an ID is the pass count. The `late` suffix means a separate two-pass schedule with the first pass off.

| Column | Identifier | Model being run |
| --- | --- | --- |
| Original | `original` | Inkling without an adapter |
| PLoRA | `full-plora` | Full ParticleGAN-trained particle adapter |
| Distilled | `distilled-lora` | The standalone standard PEFT LoRA fitted to PLoRA |
| Attention-only PLoRA | `attention-only` | The same particle adapter with learned feedback disabled |

[Challenge](comparison/pooled.csv) and [Easy](comparison/easy.csv) contain the choices for each question. [Validation](comparison/validation.csv) covers one pass only. No question text or answer keys are in these files.

## When answers differ

For each pair at a fixed depth, `left_only` and `right_only` count cases where that side was correct and the other was wrong. In `full-plora/distilled-lora`, PLoRA is on the left. `different` also includes cases where both missed the question and picked different wrong answers.

The [unique correct answers](comparison/unique.csv) file lists the question IDs where exactly one of the four methods got the right letter. A pairwise win can still be shared with a third method. Use `python mini/compare_passes.py --audit --differences changes.csv` from the checkout root to see the actual questions, four choices, answer key, model picks and correct methods locally. Add `--panel easy` for Easy. The script obtains the text and keys from the pinned ARC files.

## ParticleGAN and PLoRA

ParticleGAN trained PLoRA. The [export check](comparison/training_export.json) records identical values in all 272 tensors between the training checkpoint and the released PLoRA. On 942 one-pass Challenge questions, the checkpoint and PLoRA gave identical choices and all 3,768 option scores matched. The earlier scheduled two-pass run also matched its recorded replay. The archive now uses `plora-one` for the one-pass particle result. This renaming preserved every recorded choice, score and logit digest.

## Sources for the four-way comparison

The three configurations timed together were Original, PLoRA and Distilled. Their immutable [measurement file](standard_lora/scores.json) underlies the current four-way comparison. The attention-only one-pass, three-pass and second-pass-only predictions came from the earlier feedback study. We measured the missing fixed two-pass and one-pass validation controls on the same questions.

The [comparison plan](standard_lora/plan.json) records the calibration dose, schedules and validation check. The [primary comparison](../../README.md) uses two distinct weight files. [scores.json](standard_lora/scores.json) records per-pass strengths, correct counts, A–D logit digests and changes between PLoRA and its PEFT student.

- [Challenge](standard_lora/pooled.csv) and [Easy](standard_lora/easy.csv) each have one row per question. The last two columns are the separate late-only schedule. During pass two, `full-plora-late` uses 0.75 and `distilled-lora-late` uses 1.5. Both are off during pass one.
- [Validation](standard_lora/validation.csv) covers all 247 validation questions at one pass. [Calibration IDs](standard_lora/calibration_ids.json) identify the 896 disjoint training prompts for the fit. [Distillation record](standard_lora/distillation.json) lists the file checksums, solver settings and 32 per-question reconstruction errors.
- The archived ARC-Challenge two-pass PLoRA control at fixed strength 0.5 is `separate-constant` in [two_pass/predictions.csv](two_pass/predictions.csv). The matching Easy measurement and all PEFT measurements were collected for this study.
- [compare_passes.py](../compare_passes.py) checks question order, computes correct counts and paired changes using the official keys, and verifies predictions and score hashes against reused controls. To check every new logit, [run the corresponding GPU replay](../README.md#reproduce-any-table-cell) with `--strict`.

## Earlier feedback ablation

The [diagnostic comparison](../../docs/feedback.md) predates the standard LoRA export. It uses two settings of the same particle adapter. The ID `two` means the late-only schedule. [compare_feedback.py](../compare_feedback.py) reads these [archived scores](passes/scores.json).

| Archived setting | 1 pass | 2 passes | 3 passes |
| --- | --- | --- | --- |
| Original | `native-one` | `native-two` | `native-three` |
| Attention-only PLoRA | `q-o-1` | `q-o-2` | `q-o-3` |
| Full PLoRA | `plora-one` | `two` | `three-half` |

- [passes/pooled.csv](passes/pooled.csv) has the 942 ARC-Challenge questions. [passes/easy.csv](passes/easy.csv) has the 256 ARC-Easy questions.
- [mini/](mini/) contains the adaptive comparisons, including the [threshold choices](mini/selection.json) and [per-question timings](mini/timing.json).
- [two_pass/](two_pass/) has the two-pass validation grid, the [896-update learning curves](two_pass/curves-896.csv) and the two-predictor comparisons. The [teacher-assisted diagnostic](controller_diagnostic.json) requires privileged inputs from the teacher and sits outside the main tables.
- The files at this directory’s top level also preserve the [earlier single-predictor comparison](https://huggingface.co/ntc-ai/deloop-inkling-mini/blob/d19e2152e5a942b18d7852948385e4629b8169bc/EXPERIMENT.md). [train_ids.json](train_ids.json) lists training IDs for the overlap checks.

[Recount the primary tables](../../README.md#check-both-tables-without-a-gpu) · [What the numbers mean](../../docs/results.md)
