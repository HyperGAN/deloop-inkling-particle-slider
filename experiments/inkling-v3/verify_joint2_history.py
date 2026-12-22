"""No-update native and PG checks for the two-memory student."""

from pathlib import Path
from tempfile import TemporaryDirectory

import joint2_expert_groups as groups
import joint2_history_game as history
import run_empf as runner
import torch
from activation_prefix import prepare_prefix
from audit_loop_memory import native as teacher_forward
from compare_joint2_v20 import require
from empf_shortcut import count_blocks
from empf_tokens import stack_states
from extend_joint2 import ARM
from particlegan import ConditionalTransportInputs
from run_anima_joint2 import BUDGET, SEED
from torch.nn.functional import softplus
from verify_value_resume import compare

from deloop_inkling.native_inkling import BAND, set_passes
from deloop_inkling.train import load_checkpoint


def grad_hash(module):
    data = {k: p.grad for k, p in module.named_parameters()}
    require(
        data and all(x is not None for x in data.values()),
        "incomplete parameter gradient",
    )
    return runner.render_hash(data)


def gradients(game):
    """Exercise Core's graph check and both released PG losses without stepping."""
    ids, noise, condition, target, examples = game._batch("g")
    neutral = torch.cat([examples[i].neutral for i in ids.tolist()])
    if (
        target.shape != (2, history.SITES * history.stock.WIDTH)
        or not torch.equal(condition, torch.cat((target, neutral), dim=1))
        or condition.requires_grad
        or target.requires_grad
    ):
        raise ValueError(
            "critic did not receive the frozen target and neutral in order"
        )
    with count_blocks(game.backend.runtime.model) as calls:
        generated = game._generated(ids, examples)
    expected = len(examples)
    if calls != [expected if i in BAND else 0 for i in range(24)]:
        raise ValueError(f"unexpected native generator layer calls {calls}")
    if not torch.equal(generated, neutral):
        raise ValueError("fresh response differs from frozen T1, including memory")
    parameters = list(game.network.parameters())
    torch.autograd.grad(generated.sum(), parameters, retain_graph=True)
    fake = noise + (generated - target) / game.response_scale
    critic = game.critic
    record = game.opt_d.record
    try:
        record.prepare_step_etc(noise)
        d_adv = game.loss.d_loss(
            critic(noise, condition), critic(fake.detach(), condition)
        )
    finally:
        record.clear_step_etc()
    penalty = game.penalty(critic, noise, fake.detach(), condition)
    (d_adv + penalty).backward()
    if not any(
        p.grad is not None and p.grad.count_nonzero() for p in critic.parameters()
    ):
        raise ValueError("disconnected critic")
    game._require_finite_gradients(critic)
    critic_gradients = grad_hash(critic)
    game.opt_d.zero_grad(set_to_none=True)
    critic.requires_grad_(False)
    try:
        game.opt_g.bind_origin_sample(fake)
        f, r = critic(fake, condition), critic(noise, condition)
        adversarial = game.loss.g_loss(f, r)
        # Independently check that the public automatic capture actually used
        # both full responses and the same frozen conditioning matrix.
        explicit = game.loss.g_loss(
            f, r, transport_inputs=ConditionalTransportInputs(fake, noise, condition)
        )
        torch.testing.assert_close(adversarial, explicit)
        relative = game.loss.t1c.weight * softplus(r.detach() - f).mean()
        transport = float((adversarial - relative).detach())
        if abs(transport) < 1e-6:
            raise ValueError(
                "no conditional transport contribution on the two native pairs"
            )
        prior = game.spread(game.prior.z)
        loss = adversarial + prior
        if not torch.isfinite(torch.stack([loss, d_adv, penalty])).all():
            raise ValueError("nonfinite ParticleGAN loss or penalty")
        game.opt_g.set_sampled_rows(
            game.prior.z, torch.arange(len(game.prior.z), device=game.device)
        )
        game.opt_g.backward_with_protected(adversarial, prior)
    finally:
        critic.requires_grad_(True)
    game._require_finite_gradients(game.network)
    slider = game.backend.slider
    ups = [branch.up.weight.grad for branch in slider.projections.values()]
    if len(ups) != 25 or any(g is None or not g.count_nonzero() for g in ups):
        raise ValueError("missing native Q/O or memory gradient")
    branches = slider.projections[history.MEMORY].up.weight.grad.split(
        history.dual.HEAD
    )
    if len(branches) != 2 or any(not part.count_nonzero() for part in branches):
        raise ValueError("missing gradient on one of the two memory readouts")
    gates = int(slider.message_gains.grad.count_nonzero())
    if gates != len(BAND):
        raise ValueError("missing native message gain gradient")
    return {
        "generator_layer_calls": calls,
        "critic_gradient_sha256": critic_gradients,
        "generator_gradient_sha256": grad_hash(game.network),
        "prompt_passes": len(examples),
        "probe_replays": 0,
        "memory_up_rows": [int((m.abs().amax(1) > 0).sum()) for m in branches],
        "nonzero_up_gradients": len(ups),
        "nonzero_message_gain_gradients": gates,
        "g_loss": loss.item(),
        "d_adv": d_adv.item(),
        "d_pen": penalty.item(),
        "weighted_transport": transport,
        "prior": prior.item(),
        "response_width": noise.shape[1],
        "condition_width": condition.shape[1],
    }


@torch.no_grad()
def verify_teacher(rt, records):
    for record in records:
        ids = rt.tensor(record["ids"])
        try:
            logits, states, (h11, h17), _ = teacher_forward(
                rt, ids, record["labels"], 3
            )
            ix = sorted(record["history11"].index)
            require(
                torch.equal(logits.cpu(), record["target_margins"])
                and torch.equal(stack_states(states)[ix].cpu(), record["target"][ix])
                and torch.equal(h17[0, ix].cpu(), record["loop_memory"][ix])
                and torch.equal(h11[0, ix, 0, :].cpu(), record["history11"][ix]),
                "a frozen response or controller input differs from native T3",
            )
        finally:
            set_passes(rt.model, 1)


def verify(rt, data, factory, old, original, *, staged=None):
    """Check full logits in process or materialize inputs for a second GPU phase."""
    runner.guard(rt.device)
    if staged is None:
        verify_teacher(rt, data.rows.records)
    else:
        staged.teacher(rt, data.rows.records)
    ids = rt.tensor(data.rows.records[0]["ids"])

    @torch.no_grad()
    def observe(label):
        if staged is not None:
            return staged.observe(rt, ids, label)
        return rt.model(input_ids=ids, use_cache=False, logits_to_keep=0).logits

    ref, reference = old(rt, original, ARM, SEED, "stock", schedule_steps=BUDGET)
    try:
        reference_state = ref.slider.state_dict()
        ref_count = sum(p.numel() for p in ref.slider.parameters())
        critic = reference.critic.state_dict()
    finally:
        ref.slider.close()
    del ref, reference
    plain = observe("plain")
    require(plain.shape[:2] == ids.shape and torch.isfinite(plain).all(), "invalid T1")
    native, game = factory(rt, data, ARM, SEED, "stock", schedule_steps=BUDGET)
    slider = native.slider
    try:
        compare(critic, game.critic.state_dict())
        state = slider.state_dict()
        prefix = f"projections.{history.MEMORY}."
        count = sum(p.numel() for p in slider.parameters())
        require(
            count - ref_count == history.dual.HEAD * 16
            and set(state) - set(reference_state) == {prefix + "history_basis"}
            and all(
                torch.equal(state[k], v)
                for k, v in reference_state.items()
                if k != prefix + "up.weight"
            )
            and all(
                not b.up.weight.count_nonzero() for b in slider.projections.values()
            ),
            "unmatched initialization",
        )
        for alpha in (0.0, 1.0):
            with slider.scaled(alpha):
                require(
                    torch.equal(plain, observe(f"strength-{alpha}")),
                    "fresh slider changed native T1",
                )
        if staged is None:
            cache = prepare_prefix(rt, data.rows.records, [])
            cache.enter()
            cache.keep_training_prefix_only()
            rt.frozen_prefix_layers = tuple(range(BAND.start))
            require(torch.equal(plain, observe("cached")), "prefix cache changed T1")
        runner.guard(rt.device)
        initial = game.state_dict()
        game.load_state_dict(initial)
        restored = compare(game.state_dict(), initial)
        with game._model_stream():
            report = gradients(game)
        require(
            game.completed_steps == 0
            and not any(
                p.grad is not None or p.requires_grad for p in rt.model.parameters()
            ),
            "unexpected update or base gradient",
        )
        compare(game.network.state_dict(), initial["network"])
        compare(game.critic.state_dict(), initial["critic"])
        runner.guard(rt.device)
        with TemporaryDirectory() as tmp:
            runner.raw(rt, Path(tmp), 0, native, game, SEED)
            slider.close()
            back, _ = load_checkpoint(Path(tmp) / "RAW-0.pt", tower=rt.model.model)
            try:
                nraw = compare(back.state_dict(), state)
                with back.scaled(1.0):
                    require(
                        torch.equal(plain, observe("raw")),
                        "fresh RAW reload changed output",
                    )
            finally:
                back.close()
        with groups.grouped(rt.model.model):
            check, paired_game = factory(
                rt, data, ARM, SEED, "stock", schedule_steps=BUDGET
            )
            try:
                compare(check.slider.state_dict(), state)
                with check.slider.scaled(1.0):
                    require(
                        torch.equal(plain, observe("grouped")),
                        "grouped fresh T1 changed",
                    )
                with paired_game._model_stream():
                    second = gradients(paired_game)
                require(
                    second == report and paired_game.completed_steps == 0,
                    "grouped PG losses or gradients differ",
                )
            finally:
                check.slider.close()
        return {
            **report,
            "grouped_pg_gradients_exact": True,
            "direct_logits_pending": staged is not None,
            "exact_teacher_memory_11_and_17": [
                r["question_id"] for r in data.rows.records
            ],
            "base_frozen": True,
            **(
                {
                    "teacher_cache_exact": True,
                    "cached_prefix_logits_exact": True,
                    "fresh_identity": True,
                    "zero_bypass": True,
                    "logits_shape": list(plain.shape),
                }
                if staged is None
                else {"boundary_shape": list(plain.shape)}
            ),
            "optimizer_updates": 0,
            "unchanged_weights": True,
            "matched_initialization": True,
            "generator_parameters": count,
            "added_parameters": count - ref_count,
            "critic_parameters": sum(p.numel() for p in game.critic.parameters()),
            "full_tensors": restored,
            "raw_tensors": nraw,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(rt.device),
        }
    finally:
        slider.close()
