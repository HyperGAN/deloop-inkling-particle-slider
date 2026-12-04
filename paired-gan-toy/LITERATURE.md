# Literature & Code Sweep — Making the Direct Conditional Game Work on the Paired Metric

Scope: candidate techniques to improve the **direct game** — D(target, context) vs
D(candidate, context), context built from (input, neutral one-pass state), backbone frozen,
only a small shared adapter trains — on the **paired** (per-input conditional) metric.

Known failure modes referenced below:

- **FM-1 (useless-gradient critic):** D separates target from candidate easily, but the
  gradient it sends the adapter does little for the within-pair match (the pooled/conditional
  signal is satisfied long before the paired residual is).
- **FM-2 (reachability ceiling):** the frozen backbone + small adapter may simply not be
  able to express the teacher's per-input correction, so even a perfect critic gradient
  saturates above zero paired error.

Every source below was verified by fetching its arXiv abstract page or GitHub repo page
during this sweep (2026-12-04). StudioGAN
(https://github.com/POSTECH-CVLab/PyTorch-StudioGAN, verified live) is a useful code
reference: it has maintained PyTorch implementations of the projection discriminator,
ContraGAN's 2C loss, AC-style heads, hinge loss, spectral norm, and WGAN-GP under one
config system.

---

## 1. Projection discriminator (replace concat conditioning with an inner product)

- **Source:** Miyato & Koyama, "cGANs with Projection Discriminator", arXiv:1802.05637 —
  https://arxiv.org/abs/1802.05637. Code: https://github.com/pfnet-research/sngan_projection
  (URL given in the paper); also implemented in StudioGAN (above).
- **Mechanism:** Instead of concatenating the condition embedding to D's features, the
  discriminator logit is `yᵀ V φ(x) + ψ(φ(x))` — an inner product between an embedding of
  the condition and an intermediate feature of the response, plus an unconditional term.
  This form falls out of assuming the conditional density ratio factorises, so the
  condition can only help D via a multiplicative interaction with response features,
  not via an additive shortcut.
- **Toy mapping:** Change the critic head from `D = MLP([response; context])` to
  `D = ⟨W·context, φ(response)⟩ + ψ(φ(response))`, where context = embed(input, neutral).
  One-line architectural change in the critic; generator and losses untouched.
- **Attacks:** FM-1 — concat conditioning lets D classify using context statistics that
  are identical for target and candidate (both branches share the context), so the
  response-dependent part of the gradient is weak; the projection form forces every
  context dimension to modulate how response features are scored.
- **Cost:** S

## 2. Matching-aware discriminator: mismatched-pair negatives (GAN-CLS)

- **Source:** Reed et al., "Generative Adversarial Text to Image Synthesis",
  arXiv:1605.05396 — https://arxiv.org/abs/1605.05396. Code:
  https://github.com/reedscot/icml2016 (linked from the paper's project listings).
- **Mechanism:** D is trained on three kinds of pairs: (real response, matching
  condition) → real; (real response, **mismatched** condition) → fake; (generated
  response, matching condition) → fake. D therefore cannot pass by judging response
  realism alone; it must explicitly represent whether the response *matches* the
  condition it is shown with.
- **Toy mapping:** Add a third term to the critic loss: for each batch, permute the
  contexts across the batch and add `BCE(D(target_i, context_π(i)), 0)`. The generator
  loss is unchanged, but now the only way to raise D(candidate, own context) is to be
  the response that belongs to that context — a swapped-but-plausible response is
  exactly what D is trained to reject.
- **Attacks:** FM-1 directly, and it is the most literal fix for the pooled-vs-paired
  trap: a candidate that is a perfect response *for a different input* becomes a
  training negative instead of a free pass.
- **Cost:** S

## 3. Paired relativistic discriminator (RpGAN / RaSGAN)

- **Source:** Jolicoeur-Martineau, "The Relativistic Discriminator: A Key Element
  Missing from Standard GAN", arXiv:1807.00734 — https://arxiv.org/abs/1807.00734.
  Code: https://github.com/AlexiaJM/RelativisticGAN (linked in the paper).
- **Mechanism:** D stops estimating "probability this sample is real" in isolation and
  instead estimates "probability this real sample is more realistic than that fake
  sample": `D(x_r, x_f) = sigmoid(C(x_r) − C(x_f))`. The relativistic *paired* variant
  (RpGAN) compares a real/fake pair drawn together; the average variant (RaGAN)
  compares against the batch mean of the opposite class. The generator gradient then
  depends on the *gap* between its sample and a real sample, and does not saturate
  just because D is confident in absolute terms.
- **Toy mapping:** Exploit the natural pairing: for input *i*, form the relativistic
  score on the matched pair — `sigmoid(C(target_i, ctx_i) − C(candidate_i, ctx_i))` —
  for the D loss, and the flipped difference for the adapter loss. No architecture
  change, only the loss wiring; the pair being compared is the actual teacher/student
  pair for the same input, which is stronger than the paper's random pairing.
- **Attacks:** FM-1 — gradient magnitude now tracks the per-pair score gap instead of
  vanishing once D's absolute classification is confident, which is precisely the
  regime where the direct game stalls.
- **Cost:** S

## 4. Conditional contrastive critic loss (ContraGAN 2C loss)

- **Source:** Kang & Park, "ContraGAN: Contrastive Learning for Conditional Image
  Generation", arXiv:2006.12681 — https://arxiv.org/abs/2006.12681. Code:
  https://github.com/POSTECH-CVLab/PyTorch-StudioGAN (package named in the paper;
  repo verified — ContraGAN is one of its implemented models).
- **Mechanism:** The discriminator additionally minimises a conditional contrastive
  (InfoNCE-style) loss over embeddings of batch samples: embeddings of samples sharing
  a condition are pulled together, others pushed apart, covering both data-to-class
  and data-to-data relations. The generator is trained to also minimise this loss for
  its samples, so it is rewarded for landing in the right condition's embedding
  neighbourhood, not merely on the right side of a real/fake boundary.
- **Toy mapping:** Add an embedding head `e(response, context)` to the critic and a
  contrastive term: for candidate *i*, the positive is the teacher response for input
  *i* (same context), negatives are teacher/candidate embeddings of other inputs in
  the batch. Add `λ · InfoNCE(e(candidate_i), e(target_i), {e(·_j)})` to the adapter
  loss and the symmetric term to the critic loss. This is a pairing-aware objective
  that still trains end-to-end through the direct game's critic — it does not hand
  the adapter a distance-to-teacher loss, it makes the *critic's representation*
  pairing-aware.
- **Attacks:** FM-1 — the contrastive term gives a dense, per-pair gradient signal
  (pull toward *this* input's target neighbourhood, push from others) even when the
  real/fake logit is saturated.
- **Cost:** M

## 5. Auxiliary pairing-classification head (AC-GAN pattern)

- **Source:** Odena, Olah & Shlens, "Conditional Image Synthesis with Auxiliary
  Classifier GANs", arXiv:1610.09585 — https://arxiv.org/abs/1610.09585.
- **Mechanism:** The discriminator has two outputs: a source head (real/fake) and an
  auxiliary classifier head that must reconstruct the condition (class label) from
  the response alone. Both D and G are trained on the classification loss, so the
  generator is directly optimised to produce responses from which the condition is
  recoverable — responses that carry condition-specific information.
- **Toy mapping:** Give the critic a second head that, from (response, and *without*
  seeing the context) or from the response embedding, predicts a discretised identity
  of the input — e.g. classify which of the batch's contexts / which input-cluster
  the response belongs to, or regress the neutral state. Adapter loss gains
  `λ · CE(head(candidate_i), i)` within the batch (an in-batch classification over
  contexts, InfoNCE-equivalent in the limit). If a candidate is a great response for
  the *wrong* input, the head exposes it and the adapter is penalised.
- **Attacks:** FM-1 — creates an explicit "which input does this response belong to"
  gradient channel, the discriminative dual of the paired metric.
- **Cost:** M (S if implemented as in-batch cross-entropy over context embeddings,
  sharing machinery with candidate 4)

## 6. Discriminator feature matching (+ minibatch discrimination)

- **Source:** Salimans et al., "Improved Techniques for Training GANs",
  arXiv:1606.03498 — https://arxiv.org/abs/1606.03498. Code:
  https://github.com/openai/improved-gan (URL given in the paper).
- **Mechanism:** Feature matching changes the generator objective from "maximise D's
  output" to "match the expected activations of an intermediate D layer between real
  and generated data", which keeps giving a well-scaled gradient when D's final logit
  saturates and prevents the generator from overfitting to D's current boundary.
  Minibatch discrimination additionally lets D see cross-sample statistics within a
  batch, so it can detect when generated samples are suspiciously similar to each
  other relative to real ones.
- **Toy mapping:** Adapter loss becomes (or gains) `‖ mean_i f(target_i, ctx_i) −
  mean_i f(candidate_i, ctx_i) ‖²` on a penultimate critic layer, computed
  **per context cluster / per input group** rather than only batch-wide so the
  matching is conditional, not pooled. Optionally add a minibatch-discrimination
  layer to the critic so it can compare candidate_i against the spread of targets
  in the batch.
- **Attacks:** FM-1 (feature matching — gradient stays informative under a confident
  critic); the per-group version also guards against the adapter satisfying pooled
  feature statistics while missing per-input ones.
- **Cost:** S (feature matching) / M (with minibatch discrimination)

## 7. Lipschitz critic: spectral normalisation + hinge loss (and/or WGAN-GP)

- **Sources:** Miyato et al., "Spectral Normalization for Generative Adversarial
  Networks", arXiv:1802.05957 — https://arxiv.org/abs/1802.05957 (hinge-loss GAN
  objective used throughout; code https://github.com/pfnet-research/sngan_projection);
  Gulrajani et al., "Improved Training of Wasserstein GANs" (WGAN-GP),
  arXiv:1704.00028 — https://arxiv.org/abs/1704.00028 (code
  https://github.com/igul222/improved_wgan_training, linked in the paper).
- **Mechanism:** Spectral normalisation divides each critic weight matrix by its
  largest singular value, bounding the critic's Lipschitz constant so its gradients
  w.r.t. the response are bounded, smooth, and non-vanishing almost everywhere;
  combined with the hinge loss the critic keeps a margin-based, non-saturating
  objective. WGAN-GP achieves a similar effect by penalising ‖∇D‖ away from 1 along
  interpolations between real and fake samples.
- **Toy mapping:** Wrap every linear layer of the critic in spectral norm and switch
  both losses to hinge (`max(0, 1 − D(target, ctx))`, `max(0, 1 + D(candidate, ctx))`,
  adapter: `−D(candidate, ctx)`). Alternatively keep the architecture and add the GP
  term on interpolations between target_i and candidate_i **for the same input i** —
  the interpolation path then lies exactly along the paired residual direction, so
  the penalty shapes the gradient field precisely where the adapter travels.
- **Attacks:** FM-1 — a separating-but-flat critic is usually an over-Lipschitz /
  saturated-logit artefact; bounding D's slope converts "confident and useless" into
  a usable, roughly linear teaching signal along the residual.
- **Cost:** S (SN + hinge) / M (GP, needs double-backprop per step)

## 8. FiLM conditioning of the critic

- **Source:** Perez et al., "FiLM: Visual Reasoning with a General Conditioning
  Layer", arXiv:1709.07871 — https://arxiv.org/abs/1709.07871.
- **Mechanism:** A conditioning network produces per-feature scale (γ) and shift (β)
  parameters that affinely modulate the intermediate activations of the main network:
  `FiLM(F | γ, β) = γ ⊙ F + β`. Conditioning thus acts multiplicatively at every
  layer rather than only additively at the input, giving the condition fine-grained
  control over which features the network uses.
- **Toy mapping:** Replace input-concatenation in the critic with FiLM: a small MLP
  maps context → (γ, β) for each hidden layer of the response trunk,
  `h ← γ(ctx) ⊙ h + β(ctx)`. The critic can then implement "for *this* neutral state,
  weight these response directions" — a context-dependent scoring function rather
  than one global boundary the context merely biases.
- **Attacks:** FM-1 — same motivation as the projection discriminator (candidate 1)
  but stronger/deeper: every layer's features become context-dependent, so the
  gradient w.r.t. the candidate is context-specific by construction.
- **Cost:** M

## 9. Local (per-position) critic — PatchGAN analogue

- **Source:** Isola et al., "Image-to-Image Translation with Conditional Adversarial
  Networks" (pix2pix), arXiv:1611.07004 — https://arxiv.org/abs/1611.07004. Code:
  https://github.com/phillipi/pix2pix (linked from the project page in the paper).
- **Mechanism:** The discriminator does not emit one verdict per sample; it classifies
  every local patch independently and averages, so the adversarial loss decomposes
  into many local decisions. Low-frequency/global correctness is left to a paired
  reconstruction term, and the critic specialises in local structure it can actually
  adjudicate — the total gradient is the sum of many non-saturated local gradients.
- **Toy mapping:** If responses are sequences/states, replace the single scalar
  D(response, context) with a per-position (or per-block) critic: score each
  response slice against the corresponding slice of context and average the logits
  before the loss. In the deloop setting: one logit per token position / per band
  segment, all sharing the small critic, instead of one logit for the whole adapted
  state.
- **Attacks:** FM-1 — a single global logit can be maxed out by getting the "easy"
  global statistics right; per-slice logits keep a live gradient for every part of
  the state that is still wrong for its input. (Does not attack FM-2.)
- **Cost:** S–M (depends on how the toy's response tensor is shaped)

## 10. Two time-scale update rule + critic/adapter update-ratio tuning (TTUR)

- **Source:** Heusel et al., "GANs Trained by a Two Time-Scale Update Rule Converge
  to a Local Nash Equilibrium", arXiv:1706.08500 — https://arxiv.org/abs/1706.08500.
- **Mechanism:** Give the discriminator and generator different learning rates (in
  practice D faster than G) and, more generally, treat the update ratio as a
  first-class hyperparameter; under TTUR the stochastic approximation provably
  converges to a local Nash equilibrium where equal-rate training can cycle or
  diverge. A companion knob from the same literature is occasionally *freezing* or
  slowing the critic once it is near-optimal so the generator can catch up against a
  stationary target.
- **Toy mapping:** Sweep (lr_D / lr_adapter) ∈ {0.25, 1, 4} × and D-steps-per-G-step
  ∈ {1, 2, 5} on the direct game only, holding everything else fixed; add a variant
  that freezes D for k steps whenever its batch accuracy exceeds a threshold
  (e.g. 0.95) and unfreezes when it drops. Pure training-dynamics change, no new
  parameters.
- **Attacks:** FM-1 partially — if D races to a sharp separating solution early, the
  adapter spends training chasing a moving, saturated boundary; timescale separation
  keeps D in the informative regime longer. Honest caveat: TTUR fixes optimisation
  pathology, not a fundamentally uninformative critic signal, so it is a multiplier
  on the other candidates rather than a standalone cure.
- **Cost:** S

---

## Ranked shortlist — implement first

1. **Candidate 2 — Matching-aware mismatched-pair negatives (GAN-CLS).** The only
   candidate that directly optimises the exact failure: today a candidate that is a
   superb response *for the wrong input* is indistinguishable from a hit, because D
   never sees a right-response/wrong-context pair labelled fake. One extra permuted-
   context term in the critic loss (a few lines) converts the pooled trap into a
   training signal, stays entirely inside the direct game (no teacher-anchored
   distance is handed to the adapter), and its effect is cleanly measurable on the
   paired metric. Cheapest possible test of the hypothesis "the direct game fails
   because D is never asked the pairing question."

2. **Candidate 1 — Projection discriminator.** The canonical, principled fix for
   weak concat conditioning, with the strongest track record (it is the conditioning
   used by SNGAN/BigGAN-class models and is already implemented in StudioGAN to
   crib from). It changes *how* context enters every critic decision, which is the
   other half of FM-1: not just what D is asked, but whether the context can
   influence the response features at all. Small, orthogonal to candidate 2, and
   the two compose (projection head + mismatched negatives).

3. **Candidate 3 — Paired relativistic loss (RpGAN).** Zero new parameters, pure
   loss rewiring, and uniquely it uses the structure we actually have — a genuine
   teacher/candidate *pair per input* — instead of the paper's random pairing.
   It specifically targets the observed stall (D confident ⇒ gradient ≈ 0) by making
   the adapter's gradient proportional to the per-pair score gap. If 1+2 fix what
   D represents, this fixes how much signal flows once it does; all three are
   S-cost, composable, and ablative in a weekend-scale sweep.

*Runner-up:* candidate 7 (SN + hinge) — likely a small constant-factor win and
worth bundling as the control condition for the sweep, but it does not by itself
ask D the pairing question, so it should not displace any of the top three.
Candidate 4 (ContraGAN 2C) is the strongest M-cost option if the top three stall:
it is the only one that makes the critic's *representation* explicitly
pairing-aware, at the price of a new loss term and a λ to tune.

---

## Addendum (2026-12-04, campaign): what the production core can express

Mikkel's amendment requires all training to run through the stock
ParticleGAN core. Auditing the candidates above against
`ConditionalParticleGAN` (EMPF preset): the engine owns the loss
(EMPF formulation + its critic penalty + particle prior); the only
recipe overrides admitted are `lr`, `d_lr_mult`, `prior_lr_mult`
(plus batch/steps/particle shape), and each engine step performs
exactly one D and one G update. So candidates split:

**Expressible today (critic architecture or lr ratio — campaign-legal):**
- #1 projection discriminator → candidate PR 1 (`direct-proj`)
- #9 local/PatchGAN critic → candidate PR 2 (`direct-local`)
- #8 FiLM conditioning (critic architecture) → future candidate
- #7 spectral-norm half (critic architecture; the hinge half is not)
- #6 minibatch-discrimination layer only (feature matching is not)
- #10 TTUR learning-rate split only, via `d_lr_mult` (update-ratio
  and critic-freezing schedules are not exposed)

**NOT expressible through the stock core (loss-level changes):**
- #2 GAN-CLS mismatched-pair negatives — the sweep's #1 pick
- #3 paired relativistic loss (RpGAN)
- #4 ContraGAN 2C auxiliary contrastive loss
- #5 AC-GAN auxiliary pairing-classification loss
- #6 feature-matching generator objective
- #7 hinge loss

The engine's own source names the route for these: "alternative
objectives/optimizer laws require a separately reviewed arm." That
is a core change (a new reviewed ParticleGAN arm), not a toy change —
flagged to Mikkel in the campaign report, not silently substituted.
The campaign proceeds with the expressible candidates meanwhile.
