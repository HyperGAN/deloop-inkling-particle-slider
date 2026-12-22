# How can Inkling skip two passes?

[Results](results.md) · [Inference code](../mini/) · [Training code](../experiments/inkling-v3/README.md)

Inkling normally reads the same question through its middle layers three times. Later passes get information from the previous pass. If we run those layers only once, we lose both the extra computation and the feedback. The student learns to predict the missing feedback and to change what the attention layers do with it.

## What repeats

The text model has 24 layers. We count from zero.

| Layers | What they do | Visits for 1 / 2 / 3 passes |
| --- | --- | --- |
| 0–5 | Read the prompt and produce the starting state | 1 / 1 / 1 |
| 6–17 | Run the same twelve layers with the available feedback | 1 / 2 / 3 |
| 18–23 | Read the final result and produce the answer | 1 / 1 / 1 |

Each repeat starts from the **same input to layer 6**. Inkling remembers two signals from the previous pass, its history at layer 11 and its output at layer 17. The model’s own controller converts them into messages for the repeating layers. They belong to the current prompt.

This gives 24, 36 or 48 decoder layer evaluations. The adapter has its own cost, so [wall-clock measurements](results.md#how-long-did-scoring-take) matter too.

## How the adapter works

**Particle LoRA (PLoRA)** is a low-rank adapter whose correction depends on the token being processed. **Distillation** is how we trained it. The original model running three passes is the teacher. The same frozen model running once with the adapter is the student.

All 24 attention branches, both feedback predictors and the twelve learned feedback controls trained together. **Full PLoRA** uses the complete checkpoint. **Attention-only PLoRA** is a diagnostic setting that disables the learned feedback components at inference. The same base model, prompts, strengths and attention weights are used in both settings.

### Attention

Each of the twelve repeating layers gets two small branches. One adjusts the query that helps determine what to attend to. The other adjusts the output written back by attention. That makes **24 branches**, all in layers 6–17.

Each branch compresses its input to 16 numbers. A router uses those numbers to choose a mixture of 256 learned four-number vectors called particles. The branches share this bank and a small mixing network. Each has its own router and projections.

For a token with input `x`, bank `B` and strength `a`, the [inference code](../mini/inkling_deloop.py) computes the following.

```text
h       = down(x)
weights = softmax(B @ router(h) / sqrt(4))
u       = mixer(concat(h, weights @ B))
output  = frozen_projection(x) + a * (8 / 16) * up(u)
```

The mixture changes from token to token. A fixed addition to the original weight matrix would lose this behavior. The [attention-only comparison](../mini/attention_only.py) keeps these branches and leaves Inkling’s own feedback controls untouched.

### Feedback

The [full adapter](../mini/plora.py) uses two more branches with independent projections, sharing the same bank and mixer. On an active first pass they predict the layer 11 and layer 17 signals from the input to layer 6. Each works in a fixed set of 128 directions. A learned control in every middle layer adjusts how much of the controller’s message to use.

When the first pass runs at zero strength, both predictors stay off. Later passes use actual signals from the previous pass. This is why the two-pass setting can work with an ordinary first pass and the adapter only on the second.

| Pass count | Strengths | Full adapter behavior |
| --- | --- | --- |
| 1 | `0.5` | Predict both signals and adjust attention and feedback |
| 2 | `0, 0.75` | Read real feedback from an unmodified first pass |
| 3 | `0.5, 0.5, 0.5` | Predict on pass one, then use real feedback on passes two and three |

At zero strength the attention corrections are skipped. On repeat passes zero strength preserves Inkling’s original feedback. See the [exact gate formula](https://huggingface.co/ntc-ai/deloop-inkling-mini/blob/a37ca1eb96de1507c30e77ee5cc56578279790a8/PLORA.md).

## What did ParticleGAN train?

The teacher and student see the same question. The teacher’s third pass supplies the target layer outputs. Its second pass supplies the two feedback signals. The generator is the one-pass frozen model with the trainable adapter. Gradients flow through all twelve middle layers to the adapter.

For each prompt, the discriminator sees the output of every middle layer plus both feedback signals at four token positions. Two positions are sampled and the final prompt position counts twice. That gives 56 vectors of width 2,304. The layer outputs stay raw. The feedback inputs use Inkling’s own normalization.

| Symbol | Response for the same prompt |
| --- | --- |
| `N` | Plain one-pass states, with the starting state standing in for both missing signals |
| `T` | Three-pass teacher states and its real feedback |
| `G` | One-pass student states and its predicted feedback |

The Joint2 critic scores a candidate `C` against the target `T`, with the neutral response `N` held fixed. Its network `J` reads three vectors side by side through two 128-unit hidden layers with GELU activations. It averages the scores over positions. Both comparisons use the same noise.

```text
D(C, T, N) = 0.5 * (J(C, T, N) - J(T, C, N))
real       = D(T + noise, T, N)
fake       = D(G + noise, T, N)
```

Swapping the first two arguments reverses the sign of the score. Matching the teacher gives the two calls identical inputs. The critic runs only during training. At inference the student answers on its own.

## Training record

| Setting | Released adapter |
| --- | --- |
| Runtime | ParticleGAN 0.19.0, Particle Sliders Core 0.19.0, Joint2 with Unified v21 |
| Training set | 896 ARC-Challenge questions, no answer keys |
| Updates | 896 with two examples per update, seed 18 |
| Learning rates | Generator 0.0049932, bank 0.0411, discriminator 0.01098 |
| Shared noise scale | 0.15 |
| Conditional transport weight | 1.5 |
| Weights | Final raw parameters, no weight averaging |
| Adapter contents | 2,476,164 learned parameters and 589,824 fixed basis values |

We logged latent mean squared error and logit KL divergence as diagnostics. Neither was a loss for this checkpoint. The [earlier direct adversarial experiment](../PROBLEM.md) explains why we also looked at answer accuracy.

[Training configuration](../mini/two_pass.json) · [Per-update measurements](../mini/evaluation/two_pass/curves-896.csv) · [Checkpoint manifest](../mini/plora.json) · [Anatomy of the training code](../experiments/inkling-v3/README.md)
