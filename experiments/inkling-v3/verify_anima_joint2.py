"""Check a fresh native Joint2 game with no optimizer update or persistent weights."""

from pathlib import Path
from tempfile import TemporaryDirectory

import run_empf as runner
import torch
from anima_joint2 import RESPONSE_WIDTH
from audit_loop_memory import native as teacher_forward
from empf_shortcut import count_blocks, passes
from empf_tokens import stack_states
from particlegan import ConditionalTransportInputs
from torch.nn.functional import softplus
from verify_value_resume import compare

from deloop_inkling.native_inkling import BAND, set_passes
from deloop_inkling.train import load_checkpoint


def gradients(game):
    """Exercise Core's graph check and both released PG losses without stepping."""
    ids, noise, condition, target, examples = game._batch("g")
    neutral = torch.cat([examples[i].neutral for i in ids.tolist()])
    if (
        target.shape != (2, RESPONSE_WIDTH)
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
    gates = int(slider.message_gains.grad.count_nonzero())
    if gates != len(BAND):
        raise ValueError("missing native message gain gradient")
    return {
        "generator_layer_calls": calls,
        "prompt_passes": len(examples),
        "probe_replays": 0,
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
def verify_teacher(rt, record):
    """Compare the entire frozen prefix with the native T3 reference on the same prompt."""
    try:
        margins, states, memory, _ = teacher_forward(
            rt, rt.tensor(record["ids"]), record["labels"], 3
        )
        for name, actual in (
            ("target", stack_states(states)),
            ("target_margins", margins),
            ("loop_memory", memory[1][0]),
        ):
            if not torch.equal(actual.cpu(), record[name]):
                raise ValueError(
                    f"frozen {name} differs from the live three-pass teacher"
                )
    finally:
        set_passes(rt.model, 1)


def verify(rt, data, factory, arm, seed, horizon):
    ids = rt.tensor(data.rows[0].row.neutral_ids)
    passes(rt, 1)
    verify_teacher(rt, data.rows.records[0])
    runner.guard(rt.device)

    @torch.no_grad()
    def logits():
        return rt.model(input_ids=ids, use_cache=False, logits_to_keep=0).logits

    plain = logits()
    if plain.shape[:2] != ids.shape or not torch.isfinite(plain).all():
        raise ValueError("expected finite T1 logits at every position")
    native, game = factory(rt, data, arm, seed, "stock", schedule_steps=horizon)
    slider = native.slider
    try:
        runner.guard(rt.device)
        if any(b.up.weight.count_nonzero() for b in slider.projections.values()):
            raise ValueError("nonzero initial up-projection")
        for strength in (0.0, 1.0):
            with slider.scaled(strength):
                if not torch.equal(plain, logits()):
                    raise ValueError(
                        f"fresh native logits changed at strength {strength}"
                    )
        initial = game.state_dict()
        game.load_state_dict(initial)
        restored = compare(game.state_dict(), initial)
        with game._model_stream():
            report = gradients(game)
        runner.guard(rt.device)
        if game.completed_steps or any(
            p.requires_grad or p.grad is not None for p in rt.model.parameters()
        ):
            raise ValueError(
                "verification changed a training counter or involved a base gradient"
            )
        compare(game.network.state_dict(), initial["network"])
        compare(game.critic.state_dict(), initial["critic"])
        with TemporaryDirectory() as tmp:
            runner.raw(rt, Path(tmp), 0, native, game, seed)
            slider.close()
            restored_slider, _ = load_checkpoint(
                Path(tmp) / "RAW-0.pt", tower=rt.model.model
            )
            try:
                raw_count = compare(restored_slider.state_dict(), slider.state_dict())
                with restored_slider.scaled(1.0):
                    if not torch.equal(plain, logits()):
                        raise ValueError("RAW round trip changed logits")
            finally:
                restored_slider.close()
        return {
            **report,
            "storage": rt.storage,
            "resident_expert_layers": rt.identity.get(
                "resident_expert_layers", list(range(24))
            ),
            "base_frozen": True,
            "teacher_cache_exact": True,
            "logits_shape": list(plain.shape),
            "fresh_identity": True,
            "zero_bypass": True,
            "optimizer_updates": game.completed_steps,
            "unchanged_weights": True,
            "full_tensors": restored,
            "raw_tensors": raw_count,
            "generator_parameters": sum(p.numel() for p in slider.parameters()),
            "critic_parameters": sum(p.numel() for p in game.critic.parameters()),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(rt.device),
        }
    finally:
        slider.close()
