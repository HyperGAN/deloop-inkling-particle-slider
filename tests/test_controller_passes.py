"""Native two-pass scheduling tests using a small frozen CPU fixture."""

import pytest
import torch
from test_anima_joint2 import binding as binding  # noqa: PLC0414
from test_attention_message_slider import MemoryTower


def native(tower, x):
    blocks = x.unsqueeze(-2)
    h = x
    for index in range(6, 18):
        h = tower.layers[index](h, blocks)
        if index == 11:
            middle = h
    pair = middle.unsqueeze(-2), h
    h = x
    for index in range(6, 18):
        messages = tower.message_input(*pair, index - 6)
        h = tower.layers[index](h, blocks, messages)
    return pair, h


@pytest.mark.parametrize("separate", [False, True])
@torch.no_grad()
def test_repeat_uses_own_previous_states_and_exact_zero_and_unit(binding, separate):
    from deloop_inkling.controller_joint2 import ControllerSlider
    from deloop_inkling.joint2_slider import MEMORY, Joint2Slider

    from controller_passes import two_pass
    from memory_joint2_scale import intervene

    tower = MemoryTower(136).requires_grad_(False).eval()
    tower.config.loop_num_passes = 2
    x = torch.randn(1, 5, 136)
    original, plain = native(tower, x)
    basis = torch.eye(136)[:, :128]
    slider = (
        ControllerSlider(tower, basis, basis, "separate")
        if separate
        else Joint2Slider(tower, basis)
    ).eval()
    try:
        for branch in slider.projections.values():
            branch.up.weight.normal_(std=1e-2)
        if separate:
            slider.projections[MEMORY].history.up.weight.normal_(std=1e-2)
        slider.message_gains.copy_(torch.linspace(-0.3, 0.8, 12))
        with two_pass(slider, 0.0, 0.0) as off:
            assert torch.equal(native(tower, x)[1], plain)
        assert off.layers == 24 and off.gates == 48 and off.predicted == 0
        with two_pass(slider, 0.0, 1.0) as calls:
            pair, late = native(tower, x)
            assert torch.equal(late, native(tower, x)[1])
        assert calls.layers == 48 and calls.gates == 96 and calls.predicted == 0
        assert calls.received == 24
        assert all(torch.equal(a, b) for a, b in zip(original, pair, strict=True))
        assert not torch.equal(late, plain)
        # Independent intervention and first-pass reference from the original runner.
        tower.config.loop_num_passes = 1
        with slider.scaled(1.0), intervene(tower, original, "both"):
            assert torch.equal(tower(x), late)
        with slider.scaled(0.5):
            early_reference = tower(x)
        tower.config.loop_num_passes = 2
        with two_pass(slider, 0.5, 0.5) as both:
            (middle, prior), final = native(tower, x)
        assert torch.equal(prior, early_reference)
        assert not torch.equal(middle, original[0]) and not torch.equal(final, late)
        assert both.gates == 96 and both.predicted == 1 and both.received == 12
        with pytest.raises(RuntimeError, match="abort"), two_pass(slider, 0.75, 1.0):
            tower.layers[6](x, x.unsqueeze(-2))
            raise RuntimeError("abort")
        with pytest.raises(ValueError, match="incomplete"), two_pass(slider, 0.0, 1.0):
            tower.layers[6](x, x.unsqueeze(-2))
        with pytest.raises(ValueError, match="unexpected native"), two_pass(slider):
            tower.layers[7](x, x.unsqueeze(-2))
        with (
            pytest.raises(ValueError, match="pass strengths"),
            two_pass(slider, 0.0, float("nan")),
        ):
            pass
        with (
            pytest.raises(ValueError, match="pass strengths"),
            two_pass(slider, False, 1.0),
        ):
            pass
        assert torch.equal(native(tower, x)[1], plain)
        assert not any(
            m._forward_hooks or m._forward_pre_hooks for m in tower.modules()
        )
        assert all(m.multiplier == 0 for m in slider.projections.values())
    finally:
        slider.close()


def test_native_schedule_choices_are_complete_and_ties_favor_constants(binding):
    from score_controller_passes import GRID, choose, key, selected_points

    scores = {key(q): 152 for q in GRID}
    assert len(scores) == 25
    scores["0-1"] = scores["0.5-0.5"] = 215
    assert choose(scores) == {"constant": "0.5-0.5", "any": "0.5-0.5"}
    scores["0.25-0.75"] = scores["0-0.75"] = 219
    assert choose(scores)["any"] == "0-0.75"
    selected = selected_points({"selected": {"public": choose(scores)}}, "public")
    assert set(selected) == {(0.0, 1.0), (0.5, 0.5), (0.0, 0.75)}
    with pytest.raises(ValueError, match="incomplete"):
        choose({**scores, "0-0": 248})
    scores.pop("0-0")
    with pytest.raises(ValueError, match="incomplete"):
        choose(scores)


@torch.no_grad()
def test_standalone_controller_matches_early_and_late_passes(binding, monkeypatch):
    import sys
    from contextlib import contextmanager
    from copy import deepcopy
    from types import SimpleNamespace

    from deloop_inkling.joint2_slider import MEMORY, Joint2Slider
    from deloop_inkling.attention import Slider

    from controller_passes import two_pass
    from late_controller import late_only
    from published_controller import native_two_pass

    tower = MemoryTower(136).eval().requires_grad_(False)
    tower.config.loop_num_passes = 2
    copy = deepcopy(tower)
    model = SimpleNamespace(model=copy)
    x = torch.randn(1, 6, 136)
    slider = Joint2Slider(tower, torch.eye(136)[:, :128]).eval()
    for module in slider.projections.values():
        module.up.weight.normal_(std=0.01)
    slider.message_gains.copy_(torch.linspace(-0.1, 0.85, 12))

    @contextmanager
    def configured(m, *, strength, passes):
        assert m is model and passes == 2 and strength == 0
        yield

    def residual(state, key, h, alpha):
        projection = slider.projections[key.removeprefix("projections.")]
        return (
            binding.joint2.SharedNetBranch.forward(projection, h, slider.particles)
            * alpha
        )

    def memory(state, h, alpha):
        with Slider.scaled(slider, alpha):
            return slider.projections[MEMORY](h)

    api = SimpleNamespace(
        BAND=range(6, 18),
        MEMORY="projections." + MEMORY,
        configured=configured,
        read_adapter=lambda label, device: slider.state_dict(),
        _branch=residual,
        _predict_memory=memory,
    )
    monkeypatch.setitem(sys.modules, "inkling_deloop", api)
    try:
        for point in ((0.0, 0.0), (0.0, 1.0), (0.25, 0.25), (0.5, 0.0), (1.0, 0.75)):
            with two_pass(slider, *point):
                actual = native(tower, x)[1]
            with native_two_pass(model, *point):
                expected = native(copy, x)[1]
            assert torch.equal(actual, expected)
        # A package with neither projection head can still reproduce all late-only
        # strengths. Entry checks and cleanup apply to each native forward.
        gains = api.MEMORY + ".message_gains"
        state = {
            key: value
            for key, value in slider.state_dict().items()
            if key == gains or not key.startswith(api.MEMORY + ".")
        }
        assert len(state) == 250 and len(slider.state_dict()) == 261
        for b in (0, 0.25, 0.5, 0.75, 1):
            with two_pass(slider, 0.0, b):
                expected = native(tower, x)[1]
            with late_only(model, state, b):
                assert torch.equal(native(copy, x)[1], expected)
                assert torch.equal(native(copy, x)[1], expected)
        for invalid in (-0.01, float("nan"), 1.25, True):
            with (
                pytest.raises(ValueError, match="finite"),
                late_only(model, state, invalid),
            ):
                pass
        with pytest.raises(ValueError, match="complete"), late_only(model, state):
            copy.layers[6](x, x.unsqueeze(-2))
        with pytest.raises(ValueError, match="order"), late_only(model, state):
            copy.layers[7](x, x.unsqueeze(-2))
        with pytest.raises(RuntimeError, match="abort"), late_only(model, state):
            raise RuntimeError("abort")
        assert not any(m._forward_hooks or m._forward_pre_hooks for m in copy.modules())
        with pytest.raises(ValueError, match="complete"), native_two_pass(model):
            copy.layers[6](x, x.unsqueeze(-2))
        assert not any(m._forward_hooks or m._forward_pre_hooks for m in copy.modules())
    finally:
        slider.close()


@torch.no_grad()
def test_component_probe_restores_frozen_raw_and_native_controls(binding):
    from deloop_inkling.joint2_slider import Joint2Slider

    from controller_passes import two_pass
    from diagnose_controller_passes import components

    tower = MemoryTower(136).eval().requires_grad_(False)
    tower.config.loop_num_passes = 2
    x = torch.randn(1, 7, 136)
    base = native(tower, x)[1]
    slider = Joint2Slider(tower, torch.eye(136)[:, :128]).eval()
    try:
        for proj in slider.projections.values():
            proj.up.weight.normal_(std=0.01)
        slider.message_gains.fill_(0.45)
        saved = {k: v.clone() for k, v in slider.state_dict().items()}
        with two_pass(slider, 0.0, 0.75):
            full = native(tower, x)[1]
        observed = []
        for qo, blend in ((0.0, 0.0), (0.0, 0.75), (0.75, 0.0), (0.75, 0.75)):
            with components(slider, qo, blend):
                observed.append(native(tower, x)[1])
            assert all(branch.multiplier == 0 for _, branch in slider._attached)
        assert torch.equal(observed[0], base) and torch.equal(observed[-1], full)
        assert not torch.equal(observed[1], observed[2])
        assert all(torch.equal(v, saved[k]) for k, v in slider.state_dict().items())
    finally:
        slider.close()


@torch.no_grad()
def test_current_layer_history_only_changes_receivers_after_layer_11(binding):
    from deloop_inkling.controller_joint2 import ControllerSlider
    from deloop_inkling.joint2_slider import MEMORY

    from refresh_controller import current_history

    tower = MemoryTower(136).eval().requires_grad_(False)
    x = torch.randn(1, 5, 136)
    basis = torch.eye(136)[:, :128]
    slider = ControllerSlider(tower, basis, basis, "separate").eval()
    try:
        for branch in slider.projections.values():
            branch.up.weight.normal_(std=1e-2)
        slider.projections[MEMORY].history.up.weight.normal_(std=1e-2)
        slider.message_gains.fill_(0.5)
        seen, h11 = [], []
        with slider.scaled(0.5) as state:
            plain = tower(x)
            with (
                current_history(tower),
                tower.layers[11].register_forward_hook(
                    lambda m, args, output: h11.append(output)
                ),
                tower.message_input.register_forward_pre_hook(
                    lambda m, args: seen.append(args)
                ),
            ):
                out = tower(x)
            assert not torch.equal(out, plain)
            assert len(seen) == 12 and len(h11) == 1
            for j, (history, last, layer) in enumerate(seen):
                assert j == layer and last is state.prediction
                if j < 6:
                    assert history is state.history
                else:
                    assert torch.equal(history.squeeze(-2), h11[0])
                    assert not torch.equal(history, state.history)
            assert torch.equal(plain, tower(x))
            with pytest.raises(ValueError, match="incomplete"), current_history(tower):
                pass
            assert torch.equal(plain, tower(x))
        tower.config.loop_num_passes = 2
        with pytest.raises(ValueError, match="only T1"), current_history(tower):
            pass
    finally:
        slider.close()
