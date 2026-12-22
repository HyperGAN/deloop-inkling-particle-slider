"""Untrained identity, causal prefix constraints and exact PG replay on a fixture."""

import pytest
import torch
from test_anima_joint2 import binding as binding  # noqa: PLC0414
from test_joint2_history import fixture


@pytest.mark.parametrize("variant", ["separate", "attention", "deep"])
def test_controller_game_and_replay(variant, binding, monkeypatch, tmp_path):
    from deloop_inkling import controller_joint2 as dual
    from deloop_inkling.train import load_checkpoint

    from check_controller import gradients
    from controller_game import make_factory
    from run_empf import raw
    from verify_value_resume import compare

    rt, original, data, base, tied = fixture(binding, monkeypatch)
    make = make_factory(base, tied.keywords["history_basis"], variant)
    t = rt.model.model
    args = ("anima-joint2", 18, "stock")
    ref, old = base(rt, original, *args)
    try:
        init = ref.slider.state_dict()
        d = old.critic.state_dict()
    finally:
        ref.slider.close()
    x = torch.randn(1, 7, binding.WIDTH)
    plain = t(x)
    native, game = make(rt, data, *args)
    s = native.slider
    try:
        assert all(torch.equal(s.state_dict()[k], v) for k, v in init.items())
        assert compare(d, game.critic.state_dict()) > 0
        assert game.signature["recipe"] == old.signature["recipe"]
        assert game.loss.cond_ot_weight == old.loss.cond_ot_weight == 1.5
        assert game.signature["formulation"] == dual.geometry(variant)
        for a in (0.0, 1.0):
            with s.scaled(a):
                assert torch.equal(t(x), plain)
        proof = gradients(game)
        assert proof["nonzero_up_gradients"] == 26 and min(proof["memory_up_rows"]) > 0
        assert proof["nonzero_message_gain_gradients"] == 12
        assert proof["response_width"] == 56 * binding.WIDTH
    finally:
        s.close()
    native, game = make(rt, data, *args)
    try:
        assert game.step()["step"] == 1
        full = game.state_dict()
        second = game.step()
        state2 = game.state_dict()
        raw(rt, tmp_path, 2, native, game, 18)
        with native.slider.scaled(1.0) as m:
            on = t(x)
            assert not torch.equal(on, plain)
            assert not torch.equal(m.prediction, m.history.squeeze(-2))
            memory = native.slider.projections[dual.MEMORY]
            assert all(
                not torch.equal(init_param, v)
                for (name, v) in memory.context.state_dict().items()
                for init_param in (
                    s.projections[dual.MEMORY].context.state_dict()[name],
                )
            )
        with native.slider.scaled(0.0):
            assert torch.equal(t(x), plain)
    finally:
        native.slider.close()
    replay, resumed = make(rt, data, *args)
    try:
        resumed.load_state_dict(full)
        assert resumed.step() == second
        assert compare(state2, resumed.state_dict()) > 0
    finally:
        replay.slider.close()
    path = tmp_path / "RAW-2.pt"
    loaded, meta = load_checkpoint(path, tower=t)
    try:
        assert meta["formulation"] == dual.geometry(variant)
        with loaded.scaled(1.0):
            assert torch.equal(on, t(x))
    finally:
        loaded.close()
    other = "separate" if variant != "separate" else "deep"
    with pytest.raises(ValueError, match="incompatible"):
        dual.load_controller_checkpoint(path, t, variant=other)
    packet = torch.load(path, map_location="cpu", weights_only=True)
    packet["slider"][f"projections.{dual.MEMORY}.history_basis"][0, 0] += 0.1
    with pytest.raises(ValueError, match="unverified"):
        dual.load_controller_packet(packet, t)
    assert torch.equal(plain, t(x))


def test_causal_memory_isolation_and_matched_depths(binding, monkeypatch):
    from deloop_inkling import controller_joint2 as dual

    from controller_game import make_factory
    from verify_value_resume import compare

    rt, _, data, base, tied = fixture(binding, monkeypatch)
    args = ("anima-joint2", 18, "stock")
    x = torch.randn(2, 12, binding.WIDTH)
    future = x.clone()
    future[0, 6:] *= -4
    future[1] *= -1
    previous = x.clone()
    previous[0, :4] *= -2
    state = {}
    for variant in dual.VARIANTS:
        make = make_factory(base, tied.keywords["history_basis"], variant)
        native, _ = make(rt, data, *args)
        try:
            memory = native.slider.projections[dual.MEMORY]
            current = memory.state_dict()
            if state:
                assert compare(state, {k: current[k] for k in state}) > 0
            state = {k: v.clone() for k, v in current.items()}
            with torch.no_grad(), native.slider.scaled(1.0):
                for head in (memory, memory.history):
                    head.up.weight.normal_(std=0.003)
                pred = memory(x)
                for orig, late, early in zip(
                    pred, memory(future), memory(previous), strict=True
                ):
                    assert torch.equal(orig[0, :6], late[0, :6])
                    assert torch.equal(orig[1], early[1])
                    assert torch.equal(orig[0, 6:], early[0, 6:]) == (
                        variant == "separate"
                    )
                memory.up.weight.zero_()
                first, second = memory(x)
                assert torch.equal(first, x)
                assert torch.equal(second, pred[1])
        finally:
            native.slider.close()


def test_strict_promotion_and_ties(binding):
    import controller_trial as c

    results = {n: {a: 145 for a in c.STRENGTHS} for n in c.TRIALS}
    assert not c.choose(results)["promote"]
    results["attention"][0.75] = results["deep"][0.75] = 146
    assert c.choose(results)["promote"] and c.choose(results)["winner"] == "attention"
    results["shared"][0.5] = 146
    assert not c.choose(results)["promote"]
    results["deep"].pop(0.75)
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        c.choose(results)


def test_normalized_component_split_and_context_mask(binding, monkeypatch):
    from deloop_inkling import controller_joint2 as dual

    from controller_game import make_factory
    from controller_intervention import corrected, local_only, subspaces

    rt, _, data, base, prior = fixture(binding, monkeypatch)
    make = make_factory(base, prior.keywords["history_basis"], "attention")
    native, _ = make(rt, data, "anima-joint2", 18, "stock")
    slider = native.slider
    mem = slider.projections[dual.MEMORY]
    try:
        with torch.no_grad(), slider.scaled(1.0):
            for head in (mem, mem.history):
                head.up.weight.normal_(std=0.01)
            x = torch.randn(1, 13, binding.WIDTH)
            y = x.clone()
            y[:, :6].neg_()
            first, second = mem(x)
            with local_only(mem):
                off = mem(x)
            with local_only(mem):
                changed = mem(y)
            for a, b, c in zip((first, second), off, changed, strict=True):
                assert not torch.equal(a[:, 6:], b[:, 6:])
                assert torch.equal(b[:, 6:], c[:, 6:])
            pred = (second.unsqueeze(-2), first)
            oracle = tuple(torch.randn_like(a) for a in pred)
            norm = rt.model.model.message_input.norm
            delta, results = corrected(norm, pred, oracle, subspaces(mem))
            for j, k in enumerate(("11", "17")):
                assert 0 < results[k]["write16"] < results[k]["basis128"] < 1
                torch.testing.assert_close(
                    delta["basis128"][j] + delta["remaining"][j],
                    norm(pred[j]) + norm(oracle[j]),
                )
    finally:
        slider.close()


def test_same_initial_discriminator_inputs_and_loss(binding, monkeypatch):
    from check_controller import gradients as independent
    from controller_game import make_factory
    from verify_joint2_history import gradients as tied

    rt, _, data, base, old = fixture(binding, monkeypatch)

    def inspect(make, probe):
        native, game = make(rt, data, "anima-joint2", 18, "stock")
        try:
            with game._model_stream():
                return probe(game)
        finally:
            native.slider.close()

    reference = inspect(old, tied)
    for variant in ("separate", "attention", "deep"):
        make = make_factory(base, old.keywords["history_basis"], variant)
        result = inspect(make, independent)
        for key in (
            "response_width",
            "condition_width",
            "critic_gradient_sha256",
            "generator_layer_calls",
            "g_loss",
            "d_adv",
            "d_pen",
            "prior",
            "weighted_transport",
        ):
            assert result[key] == reference[key]


def test_answer_audit_requires_finite_logits_matching_order_and_labels(binding):
    from audit_controller import verify_items

    rows = [
        {"id": str(i), "choices": {"label": list("1234")}, "answerKey": str(i + 1)}
        for i in range(4)
    ]
    items = [
        {
            "id": str(i),
            "choice": "A",
            "gold": "ABCD"[i],
            "logits": [2.0, 0.2, -0.5, 1.4],
        }
        for i in range(4)
    ]
    assert verify_items(items, rows)["correct"] == 1
    with pytest.raises(ValueError):
        verify_items(items[::-1], rows)
    for changes in (
        {"gold": "C"},
        {"choice": "B"},
        {"logits": [1.0, 0.0, float("nan"), 0.0]},
    ):
        with pytest.raises(ValueError):
            verify_items([{**items[0], **changes}, *items[1:]], rows)


def test_recomputation_preserves_the_exact_vjp_and_module_names(binding):
    from contextlib import ExitStack
    from types import SimpleNamespace

    from torch import nn

    from checkpoint_controller import recompute

    tower = SimpleNamespace(layers=nn.ModuleList([nn.Module() for _ in range(24)]))
    for block in tower.layers:
        block.mlp = nn.Sequential(nn.Linear(7, 17), nn.SiLU(), nn.Linear(17, 7))
    tower.layers.eval().requires_grad_(False)
    x = torch.randn(2, 13, 7, requires_grad=True)
    vector = torch.randn_like(x)

    def run():
        current = x
        for i in range(6, 18):
            current = current + tower.layers[i].mlp(current)
        first = torch.autograd.grad(current.sum(), x, retain_graph=True)[0]
        return current, first, torch.autograd.grad(current, x, grad_outputs=vector)[0]

    params = dict(tower.layers.named_parameters())
    rng = torch.random.get_rng_state()
    y, check, g = run()
    with ExitStack() as scope:
        recompute(tower, scope)
        z, recheck, d = run()
        assert torch.equal(y, z) and torch.equal(g, d) and torch.equal(check, recheck)
        with torch.no_grad():
            assert torch.equal(
                tower.layers[6].mlp(x), tower.layers[6].mlp.forward.__wrapped__(x)
            )
    assert not any("forward" in vars(m.mlp) for m in tower.layers)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert len(params) == len(dict(tower.layers.named_parameters()))
    assert all(params[k] is v for k, v in tower.layers.named_parameters())
    assert all(v.grad is None for v in params.values())


def test_pass_order_and_cleanup_for_privileged_control(binding):
    from types import SimpleNamespace

    from transfer_controller import capture

    class Messages(torch.nn.Module):
        def forward(self, history, exit_state, layer):
            return history + exit_state + layer

    model = SimpleNamespace(message_input=Messages())

    def run(depth):
        for step in range(1, depth):
            for i in range(12):
                model.message_input(step, -step, i)
        return "A"

    assert capture(model, run, 3, "A") == [(1, -1), (2, -2)]
    with pytest.raises(ValueError):
        capture(model, run, 3, "C")
    with pytest.raises(ValueError):
        capture(model, lambda _: "A", 3, "A")
    assert not model.message_input._forward_pre_hooks


def test_frozen_message_replay_keeps_one_live_gate_hook_and_two_backwards(binding):
    from contextlib import ExitStack
    from types import SimpleNamespace

    from torch import nn

    from checkpoint_controller import recompute

    tower = SimpleNamespace(layers=nn.ModuleList([nn.Module() for _ in range(24)]))
    names = (
        "attention_input",
        "mlp_input",
        "mlp",
        "q_message_gate",
        "k_message_gate",
        "v_message_gate",
        "mlp_message_gate",
    )
    tower.message_input = (
        nn.Sequential(nn.Linear(3, 3), nn.Tanh()).eval().requires_grad_(False)
    )
    for block in tower.layers[6:18]:
        for key in names:
            setattr(block, key, nn.Sequential(nn.Linear(3, 3), nn.SiLU()))
    tower.layers.eval().requires_grad_(False)
    gate = tower.layers[8].q_message_gate
    factor = torch.tensor(1.5, requires_grad=True)
    x = torch.randn(2, 4, 3, requires_grad=True)
    calls = []

    def blend(m, args, y):
        calls.append(m)
        return args[0] + factor * (y - args[0])

    def invoke():
        with gate.register_forward_hook(blend):
            output = gate(tower.message_input(x))
        first = torch.autograd.grad(output.sum(), (x, factor), retain_graph=True)
        second = torch.autograd.grad(output.square().sum(), (x, factor))
        return (output, *first, *second)

    base = invoke()
    with ExitStack() as scope:
        recompute(tower, scope, include_messages=True)
        result = invoke()
    assert all(torch.equal(a, b) for a, b in zip(base, result, strict=True))
    assert calls == [gate, gate]
    assert "forward" not in vars(gate) and not gate._forward_hooks
    assert all(p.grad is None for p in tower.layers.parameters())


def test_reserve_keeps_lower_limit_and_restores_diagnostic_on_guard(
    binding, monkeypatch
):
    from types import SimpleNamespace

    import reserve_controller as worker

    calls = []
    mib = 2**20
    gpu = SimpleNamespace(
        empty_cache=lambda: calls.append("clear"),
        mem_get_info=lambda _: (8000 * mib, 40000 * mib),
        memory_reserved=lambda _: 14500 * mib,
        max_memory_allocated=lambda _: 16000 * mib,
        get_per_process_memory_fraction=lambda _: 0.41,
        set_per_process_memory_fraction=lambda limit, _: calls.append(limit),
    )
    monkeypatch.setattr(worker, "torch", SimpleNamespace(cuda=gpu))
    monkeypatch.setattr(worker, "guard", lambda device: calls.append("guard"))
    runtime = SimpleNamespace(device="test")

    def original(rt, number):
        assert rt is runtime
        calls.append(number)
        raise RuntimeError("interrupted")

    commit = SimpleNamespace(observe=original)
    with (
        pytest.raises(RuntimeError, match="interrupted"),
        worker.bounded_measurements(commit),
    ):
        commit.observe(runtime, number=118)
    assert calls == ["clear", "guard", 0.41, 118, "clear"]
    assert commit.observe is original
