# Can a GAN teach a small adapter to match a particular response?

[Current method](docs/method.md) · [Latest results](docs/results.md)

Suppose a teacher produces a reference response for every prompt. We want a small adapter on a frozen network to reproduce the teacher’s behavior for **that same prompt**. Matching the overall distribution can miss this goal. If two questions exchange correct answers, the distribution of answers stays the same while both answers become wrong.

This note records an **earlier experiment** with a direct discriminator. The current student uses [Joint2 and two feedback predictors](docs/method.md#what-did-particlegan-train).

## The direct game

The teacher and student see the same prompt. The discriminator compares each response with the same prompt-specific context.

```text
neutral   = frozen_network(input)
target    = reference(input)
candidate = frozen_network_with_adapter(input)
context   = context_from(input, neutral)

real_score = D(target,    context)
fake_score = D(candidate, context)
```

The context needs enough information to identify the pair. During the generator update, gradients pass through the frozen model into the adapter. A discriminator can learn to separate the two responses while giving the adapter little guidance about how to close the gap. The adapter itself may also be unable to reach some of the teacher’s states.

## What we tried on Inkling

We compared the final pass of the three-pass teacher with a one-pass student. We collected four token positions in each of the twelve middle layers. The rank-8 adapter shared 128 four-dimensional particles across the query and output projections. The discriminator scored each layer and had a direct linear connection from the candidate state to its score.

This experiment used ParticleGAN 0.16.0 and Unified v17. Conditional transport was disabled because the response was 110,592 numbers wide and the implementation then required a dense allocation. The released Joint2 run used ParticleGAN 0.19.0 with conditional transport enabled.

## Where improvement stalled

We tested 16 configurations on 448 training prompts and 16 held-out prompts. After 112 updates, the plain per-layer critic gave a mean squared error of 4.9215. Adding the direct connection brought it to 3.4936 and tuning the learning rates brought it to 3.4637. We continued only that winner.

| Update | Generator loss | Critic adversarial loss | Held-out MSE at strength 1 | Teacher logit KL |
| ---: | ---: | ---: | ---: | ---: |
| 28 | 4.8219 | 0.078107 | 3.8249 | 0.7701 |
| 112 | 9.9061 | 0.007753 | 3.4637 | 0.8413 |
| 200 | 12.4669 | 0.003410 | 3.4656 | 0.9497 |
| 336 | 13.0957 | 0.004163 | 3.5574 | 1.1273 |
| 448 | 12.8872 | 0.001949 | 3.6716 | 1.3097 |

As the critic loss fell, the student’s hidden-state error flattened and its next-token predictions moved farther from the teacher. Lowering strength to 0.75 at step 448 gave a held-out MSE of 3.3930. We checked whether that change helped answer questions.

## Did it help the answers?

These are three early ARC panels, with 216 questions altogether. The later [942-question study](docs/results.md) used a different selection and a different adapter.

| Configuration | First 24 | Next 96 | Audit 96 | Total |
| --- | ---: | ---: | ---: | ---: |
| Plain one pass | 5 | 22 | 27 | 54/216 |
| 112 updates at strength 1 | 8 | 31 | 32 | 71/216 |
| 448 updates at strength 1 | 9 | 24 | 29 | 62/216 |
| 448 updates at strength 0.75 | 6 | 29 | 39 | 74/216 |
| Original three-pass teacher | 21 | 92 | 92 | 205/216 |

At the same strength, continuing from step 112 to 448 lost nine correct answers. Adjusting the strength recovered those nine and added three. The best result here closed 20 of the 151 answers separating the one-pass model from its teacher. That gap motivated the later work on the two signals Inkling normally sends back between passes.
