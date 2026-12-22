# Finding a result

The [main tables](../../README.md) use [passes/scores.json](passes/scores.json). Each row of the two prediction files contains an ARC question ID and one choice for each of the nine settings. The [checker](../compare_passes.py) reads the original answer keys from the pinned AI2 files. The prediction files contain no question text or answer keys.

| README column | 1 pass | 2 passes | 3 passes |
| --- | --- | --- | --- |
| Original | `native-one` | `native-two` | `native-three` |
| PLoRA | `q-o-1` | `q-o-2` | `q-o-3` |
| Distilled | `distilled` | `two` | `three-half` |

- [passes/pooled.csv](passes/pooled.csv) has the 942 ARC-Challenge questions. [passes/easy.csv](passes/easy.csv) has the 256 ARC-Easy questions.
- [mini/](mini/) contains the adaptive comparisons, including the [threshold choices](mini/selection.json) and [per-question timings](mini/timing.json).
- [two_pass/](two_pass/) has the two-pass validation grid, the [896-update learning curves](two_pass/curves-896.csv) and the two-predictor comparisons. The [teacher-assisted diagnostic](controller_diagnostic.json) requires privileged inputs from the teacher and sits outside the main tables.
- The files at this directory’s top level also preserve the [earlier single-predictor comparison](https://huggingface.co/ntc-ai/deloop-inkling-mini/blob/d5433af789400080d9f94b9f6e69828eaf1e6372/EXPERIMENT.md). [train_ids.json](train_ids.json) lists training IDs for the overlap checks.

[Recount both tables](../../README.md#check-both-tables-without-a-gpu) · [What the numbers mean](../../docs/results.md)
