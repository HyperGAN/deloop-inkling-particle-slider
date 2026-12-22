"""The expanded memory projection is an isolated change to the paired game."""

from functools import partial
from importlib import import_module

import pytest
import torch
from test_anima_joint2 import binding as binding  # noqa: PLC0414 -- reuse pytest fixture
from test_anima_joint2 import toy_components


def test_wide_memory_matched_initialization_raw_and_full_replay(
    binding, monkeypatch, tmp_path
):
    from run_empf import raw
    from verify_anima_joint2 import gradients
    from verify_value_resume import compare

    from deloop_inkling.train import load_checkpoint

    experiment = import_module("run_joint2_wide")
    wide = experiment.wide
    rt, data, options = toy_components(binding, "joint2", monkeypatch)
    tower = rt.model.model
    base = partial(binding.create_game, **options)
    variant = experiment.make_factory(base)
    args = (rt, data, "anima-joint2", 18, "stock")
    old, reference = base(*args)
    try:
        init = old.slider.state_dict()
        critic = reference.critic.state_dict()
        count = sum(p.numel() for p in old.slider.parameters())
    finally:
        old.slider.close()
    x = torch.randn(1, 7, 136)
    original = tower(x)
    native, game = variant(*args)
    key = wide.MEMORY
    try:
        head = native.slider.projections[key]
        assert head.scale == 8 / 128
        assert head.net is native.slider.net
        assert head._particles is native.particles
        assert set(native.slider.state_dict()) == set(init)
        assert sorted(
            k
            for k, t in native.slider.state_dict().items()
            if not torch.equal(init[k], t)
        ) == [f"projections.{key}.{part}.weight" for part in ("down", "up")]
        assert (
            sum(p.numel() for p in native.slider.parameters()) - count
            == (136 + 129) * 112
        )
        assert compare(critic, game.critic.state_dict()) > 0
        assert game.signature["formulation"] == wide.geometry()
        assert game.signature["recipe"] == reference.signature["recipe"]
        assert game.loss.cond_ot_weight == reference.loss.cond_ot_weight == 1.5
        assert all(
            not b.up.weight.count_nonzero() for b in native.slider.projections.values()
        )
        with native.slider.scaled(1.0) as memory:
            assert torch.equal(tower(x), original)
            assert torch.equal(memory.prediction, x)
        h = head.down(x)
        expected = torch.cat(
            [
                binding.joint2.SharedNetBranch.routed(head, lane, native.particles)
                for lane in h.split(16, -1)
            ],
            -1,
        )
        torch.testing.assert_close(head.routed(h, native.particles), expected)
        report = gradients(game)
        assert report["nonzero_up_gradients"] == 25
        assert report["nonzero_message_gain_gradients"] == 12
        assert all(
            lane_grad.count_nonzero() for lane_grad in head.up.weight.grad.split(16, 1)
        )
    finally:
        native.slider.close()
    native, game = variant(*args)
    try:
        assert game.step()["step"] == 1
        first = game.state_dict()
        reference_step = game.step()
        expected_state = game.state_dict()
        raw(rt, tmp_path, 2, native, game, 18)
        with native.slider.scaled(1.0):
            changed = tower(x)
            assert not torch.equal(original, changed)
        with native.slider.scaled(0):
            assert torch.equal(original, tower(x))
    finally:
        native.slider.close()
    replay, again = variant(*args)
    try:
        again.load_state_dict(first)
        assert again.step() == reference_step
        assert compare(again.state_dict(), expected_state) > 0
    finally:
        replay.slider.close()
    path = tmp_path / "RAW-2.pt"
    loaded, meta = load_checkpoint(path, tower=tower)
    try:
        assert meta["formulation"] == wide.geometry()
        assert compare(loaded.state_dict(), native.slider.state_dict()) > 0
        with loaded.scaled(1.0):
            assert torch.equal(tower(x), changed)
    finally:
        loaded.close()
    packet = torch.load(path, weights_only=True)
    with pytest.raises(ValueError, match="incompatible"):
        import_module("deloop_inkling.joint2_slider").load_joint2_packet(packet, tower)
    for k, bad in [
        ("ema_decay", 0.98),
        ("response_binding", binding.FAMILY),
        ("parameters", count),
        ("basis_sha256", "invalid"),
        ("formulation", {**wide.geometry(), "memory_rank": 16}),
    ]:
        altered = {**packet, "run": {**packet["run"], k: bad}}
        with pytest.raises(ValueError):
            wide.load_wide_packet(altered, tower)
        assert torch.equal(tower(x), original)
        assert not hasattr(tower.layers[6].self_attn.q_proj.linear, "_inkling_slider")
