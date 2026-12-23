# Convert the particle adapter to standard LoRA

[Results](../../../docs/results.md) · [Use the released files](../../../mini/README.md) · [Source training](../README.md)

This is the **second** distillation. The first taught a particle adapter to help Inkling answer in one pass. Here we freeze that adapter and fit a standard PEFT LoRA to its behavior inside the model. The target is the released **full PLoRA at strength 0.5** on a one-pass Inkling text tower. The conversion uses no optimizer or answer labels.

## What transfers

We followed [Inkling’s text integration](https://github.com/HyperGAN/inkling-particle-slider/blob/d951ac3b04229f736cf8cc032cc084ffd0cd3cce/src/inkling2_sliders/paired_runtime.py) and reused [Particle Sliders’ text fitter](https://github.com/HyperGAN/particle-sliders/blob/d1fa0e279c994fff4e25a474d5ebd49af0eff2a6/packages/particle-sliders-vibe/src/particle_sliders_vibe/text_distill.py#L33-L107) and [ridge solver](https://github.com/HyperGAN/particle-sliders/blob/d1fa0e279c994fff4e25a474d5ebd49af0eff2a6/packages/particle-sliders-core/src/particle_sliders/distillation.py). The script checks both source files by SHA-256.

1. [Collect](collect.py) one prefill per question with both feedback predictors and all feedback controls active. The task asks for one letter, so the prefill determines the answer. Each of 24 attention projections supplies 16 evenly spaced input rows and the corresponding routed vectors before the up-projection. Inputs come from the full teacher trajectory. We check the reconstructed branch outputs against the PLoRA runner.
2. [Fit](fit.py) each projection separately with `text_distill._fit`. Each prompt gets equal weight. The 896 [training IDs](../../../mini/evaluation/standard_lora/calibration_ids.json) give 14,336 rows per projection. We fit a single linear down-projection A to the routed vectors and keep the original up-projection B. The targets include the teacher strength 0.5 and its original 8/16 scale. The new PEFT adapter uses rank 16 and alpha 16. Its default strength is 1.
3. [Measure](measure.py) the saved A and B matrices through `PeftModel.from_pretrained` in a fresh process. It compares full next-token logits with direct matrix application and checks that disabling PEFT restores the base at each depth. It checks the faster frozen expert dispatch against the original implementation. It then saves each question’s four option scores before consulting any answer keys.
4. [Score](report.py) the saved predictions, joining by question ID in the frozen ARC order. The primary settings use the same adapter on every pass. The separate scheduled comparison runs pass one with the adapter off, then uses PLoRA at 0.75 or LoRA at 1.5. The latter is a rescaling of the same static fit.

For a row of inputs `x`, the student adds `(x Aᵀ) Bᵀ` to the projection output. The [solver](https://github.com/HyperGAN/particle-sliders/blob/d1fa0e279c994fff4e25a474d5ebd49af0eff2a6/packages/particle-sliders-core/src/particle_sliders/distillation.py) uses FP64 and a ridge coefficient of 0.01 times the mean diagonal of the input Gram matrix, floored before multiplication at 1e−8. The export holds 48 FP32 matrices. Neither the particle bank nor the learned feedback machinery runs at inference. Those feedback operations have no direct representation in these linear weight updates. On later passes Inkling still has its native feedback.

### What differs from text Vibe

This is a host integration for an existing deloop checkpoint. It uses Inkling’s one-letter prompts and the 896 original training questions in their dataset option order. It does not need a Vibe run folder, a language judge or extended reply sampling. The collector reads only question IDs, question text and choices. It checks that training and evaluation questions are disjoint by ID and normalized question text. The first 32 validation questions measure relative squared reconstruction error on the teacher’s inputs. They never enter the fit.

The behavioral check uses multiple-choice accuracy. **How much of the full adapter’s gain over base survived?** Before scoring, we chose the text fitter’s 25% tolerance for net extra correct answers on 247 validation questions. Original gets 63 and PLoRA gets 201, so LoRA needs 167 through 235 correct to land within 25% of the gain of 138. This is a task-specific diagnostic. Neither this check nor the projection error selects another strength or checkpoint. See [measured gains and limits](../../../docs/results.md).

## Reproduce the conversion

Run these commands in Bash from the repository root, with Python 3.12 on a CUDA GPU. The reference run used a 48 GB NVIDIA RTX A6000. Allow about 20 GB for Inkling and 2 GB for activation shards. Use an empty work directory. The `mini` package supplies the inference code, the pinned model manifest and the question IDs.

```bash
python3.12 -m venv .venv-convert
source .venv-convert/bin/activate
python -m pip install -r mini/requirements.txt
work=$(mktemp -d)
src="$PWD/experiments/inkling-v3/standard_lora"
mini="$PWD/mini"
export PYTHONPATH="$mini:$PWD/src/deloop_inkling:$src"
git init -q "$work/shared"
git -C "$work/shared" fetch -q --depth 1 --no-tags \
  https://github.com/HyperGAN/particle-sliders.git \
  d1fa0e279c994fff4e25a474d5ebd49af0eff2a6
git -C "$work/shared" checkout -q --detach FETCH_HEAD
shared="$work/shared/packages"
hf download ntc-ai/deloop-inkling-mini deloop-inkling-mini.safetensors \
  --revision d19e2152e5a942b18d7852948385e4629b8169bc --local-dir "$mini"
hf download nokeepai/Inkling-2-Mini-Unbound \
  --revision 14d5c3e1ced6140d2f150feb74e4c60f65be7bf5 --local-dir "$work/base" \
  config.json generation_config.json chat_template.jinja \
  model-00001-of-00001.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json
hf download allenai/ai2_arc --repo-type dataset \
  --revision 210d026faf9955653af8916fad021475a3f00453 --local-dir "$work/arc" \
  ARC-Challenge/{train,validation,test}-00000-of-00001.parquet \
  ARC-Easy/test-00000-of-00001.parquet
arc="$work/arc/ARC-Challenge"
panels=(--validation "$arc/validation-00000-of-00001.parquet"
        --test "$arc/test-00000-of-00001.parquet"
        --easy "$work/arc/ARC-Easy/test-00000-of-00001.parquet")
inputs=(--base "$work/base" --evidence "$mini/evaluation" "${panels[@]}")
```

Use the pinned Particle Sliders source only for the fit. The clean inference process does not import the fitter. To minimize GPU memory, collection and fitting run in separate processes. Each step checks its inputs and previous outputs before reusing them.

```bash
python "$src/collect.py" "${inputs[@]}" \
  --train "$arc/train-00000-of-00001.parquet" --out "$work/collection"
PYTHONPATH="$PYTHONPATH:$shared/particle-sliders-core/src:$shared/particle-sliders-vibe/src" \
  python "$src/fit.py" --base "$work/base" --calibration "$work/collection" \
  --ids "$mini/evaluation/standard_lora/calibration_ids.json" --out "$work/artifacts"
```

The two files under `$work/artifacts/standard-lora/` form the adapter. The adjacent `distillation.json` records the calibration and file digests. Floating-point kernels and file metadata can affect checksums across environments. The published runner verifies the released checksums. Use the measurement script below to evaluate a fresh fit.

## Reproduce the comparison

The first process loads only the standard LoRA. The second supplies the missing fixed-strength two-pass PLoRA control on Easy. All other base and particle predictions already exist in [the archive](../../../mini/evaluation/README.md). Scoring requires all prediction sets to be complete and uses a new output directory.

```bash
python "$src/measure.py" "${inputs[@]}" \
  --adapter "$work/artifacts/standard-lora" --out "$work/peft"
python "$src/measure.py" "${inputs[@]}" --out "$work/source" \
  --modes source --panels easy
mkdir "$work/report"
cp "$mini/evaluation/standard_lora/calibration_ids.json" "$work/report/"
python "$src/report.py" --study "$work" "${panels[@]}" --out "$work/report"
```

For a quick recount with no GPU or weights, run the [audit commands](../../../README.md#check-both-tables-without-a-gpu) instead.

## Reproduce the diagnostic and timings

Both checks use the **released** pair of adapters and their saved predictions. In the same shell, fetch the two standard files into the checkout.

```bash
hf download ntc-ai/deloop-inkling-mini \
  standard-lora/adapter_config.json standard-lora/adapter_model.safetensors \
  --revision d19e2152e5a942b18d7852948385e4629b8169bc --local-dir "$mini"
python "$src/feedback_control.py" --base "$work/base" \
  --test "$arc/test-00000-of-00001.parquet" \
  --validation "$arc/validation-00000-of-00001.parquet" \
  --work "$work/control" --out "$work/control-report"
python "$src/timing.py" --base "$work/base" \
  --test "$arc/test-00000-of-00001.parquet" --out "$work/timing.json"
```

- The [feedback control](feedback_control.py) keeps the PEFT matrices fixed and adds back PLoRA’s predictors and gates at 0.5. It suppresses every original query and output correction with separate zero up-projections. Neither source file changes. The study compares 942 matched one-pass answers. The control needs the particle runtime and cannot be served as a standalone PEFT file.
- The [timing study](timing.py) compares the original model, PLoRA and PEFT LoRA at each of three depths on the same 64 questions as the earlier timing study. It creates separate module trees that share frozen base tensors, qualifies the graph separation, warms up each condition and rotates the order. It runs the native release kernels. It checks all 576 selected answers and retains every measured duration. The timing run is distinct from the isolated accuracy run.


## Compare the models question by question

The four-way [comparison](../../../mini/evaluation/comparison/scores.json) also includes attention-only PLoRA. It uses the same particle checkpoint and disables the predictors and learned feedback gates after training. This run has no standard LoRA attached. We reused the existing one-pass, three-pass and second-pass-only measurements. [attention_control.py](attention_control.py) measures the missing fixed two-pass comparisons and the validation control. [answers.py](answers.py) joins those predictions to the released measurements and counts the actual answer changes.

```bash
python "$src/attention_control.py" "${inputs[@]}" --out "$work/attention"
python "$src/answers.py" "${panels[@]}" --work "$work/attention" --out "$work/four-way"
python "$mini/compare_passes.py" --audit --parquet "$arc/test-00000-of-00001.parquet" \
  --differences "$work/changes.csv"
```

The first two commands extend the published measurement files with the new control. The final command uses the published four-way evidence. A model can get a question right when another misses it, even when its total accuracy is lower. The [paired counts](../../../docs/results.md#which-answers-changed) and [unique wins](../../../mini/evaluation/comparison/unique.csv) distinguish these cases.
