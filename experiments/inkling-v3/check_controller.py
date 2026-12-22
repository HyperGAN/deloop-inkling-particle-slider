"""Verify the native graph, isolated generator change and public PG transport."""

import torch
from deloop_inkling.native_inkling import BAND
from particlegan import ConditionalTransportInputs
from torch.nn.functional import softplus

import joint2_history_game as history
from empf_shortcut import count_blocks
from verify_joint2_history import grad_hash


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
    memory = slider.projections[history.MEMORY]
    ups = [
        branch.up.weight.grad
        for branch in (*slider.projections.values(), memory.history)
    ]
    if len(ups) != 26 or any(g is None or not g.count_nonzero() for g in ups):
        raise ValueError("missing native Q/O or memory gradient")
    branches = (memory.up.weight.grad, memory.history.up.weight.grad)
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
