"""Protect the causal two-memory shortcut and its RAW and FULL replay."""

from dataclasses import replace
from functools import partial
from importlib import import_module

import pytest
import torch
from test_anima_joint2 import binding as binding  # noqa: PLC0414
from test_anima_joint2 import toy_components


def fixture(binding, monkeypatch):
    import joint2_history_game as history
    from joint2_diversity import SelectedStates, table_hash, two_visits
    from particle_sliders.audio import AudioRow

    rt, data, options = toy_components(binding, "joint2", monkeypatch)
    w = binding.WIDTH
    n = 11
    table = {"parent": "rotated", "bounds": [[n], [n]], "tables": [], "ids": ["0", "1"]}
    entries = {}
    for j, r in enumerate(data.rows.records):
        ids = (j, *range(1, n))
        x = torch.randn(1, n, w)
        with binding.memory.capture(rt.model) as (states, _):
            rt.model.model(x)
        neutral = torch.stack([states[i][0] for i in binding.BAND], 1)
        row = AudioRow(ids, ids)
        entry = (x, x.unsqueeze(-2), {i: {} for i in binding.BAND})
        entries[ids] = entry
        positions = two_visits("rotated", [n], r["offset"])
        table["tables"].append(positions)
        loc = sorted({p for visit in positions for p in visit})
        r.update(
            ids=ids,
            row=row,
            entry=entry,
            question_id=str(j),
            neutral=neutral,
            target=torch.randn_like(neutral),
            loop_memory=torch.randn_like(x[0]),
            history11=SelectedStates(loc, torch.randn(len(loc), w)),
        )
    table["sha256"] = table_hash(table["tables"])
    data = replace(data, entries=entries)
    pair = replace(
        data,
        rows=history.HistoryCorpus(
            data.rows.records,
            "f",
            "m",
            rt,
            table,
            history_sha="memory11",
            checking=True,
        ),
    )
    base = partial(binding.create_game, **options)
    changed = history.make_factory(base, torch.eye(w)[:, 8:])
    return rt, data, pair, base, changed


def test_two_memory_indices_neutral_and_order(binding, monkeypatch):
    rt, old, new, _, _ = fixture(binding, monkeypatch)
    norm = rt.model.model.message_input.norm
    for i, r in enumerate(old.rows.records):
        for visit in (0, 1):
            sample = new.rows.sample(i, visit)
            ix = list(sample.indices)
            assert (
                sample.target.shape == sample.neutral.shape == (1, 56 * binding.WIDTH)
            )
            assert torch.equal(
                sample.target[0, : 48 * binding.WIDTH], r["target"][ix].flatten()
            )
            assert torch.equal(
                sample.target[0, 48 * binding.WIDTH : 52 * binding.WIDTH],
                norm(r["loop_memory"][ix]).flatten(),
            )
            assert torch.equal(
                sample.target[0, 52 * binding.WIDTH :],
                norm(r["history11"][ix]).flatten(),
            )
            assert torch.equal(
                sample.neutral[0, -4 * binding.WIDTH :],
                sample.neutral[0, -8 * binding.WIDTH : -4 * binding.WIDTH],
            )
            assert torch.equal(
                new.rows.condition(sample),
                torch.cat((sample.target, sample.neutral), dim=1),
            )


def test_history_raw_full_gradients_and_pure_pg(binding, monkeypatch, tmp_path):
    from run_empf import raw
    from verify_joint2_history import gradients
    from verify_value_resume import compare

    from deloop_inkling.train import load_checkpoint

    dual = import_module("deloop_inkling.history_joint2")
    rt, original, data, base, make = fixture(binding, monkeypatch)
    t = rt.model.model
    args = ("anima-joint2", 18, "stock")
    ref, old = base(rt, original, *args)
    try:
        n = sum(p.numel() for p in ref.slider.parameters())
        init = ref.slider.state_dict()
        d = old.critic.state_dict()
    finally:
        ref.slider.close()
    x = torch.randn(1, 7, binding.WIDTH)
    plain = t(x)
    native, game = make(rt, data, *args)
    s = native.slider
    try:
        prefix = f"projections.{dual.MEMORY}."
        assert sum(p.numel() for p in s.parameters()) == n + 2064
        assert {
            k
            for k, v in s.state_dict().items()
            if k not in init or not torch.equal(v, init[k])
        } == {prefix + "up.weight", prefix + "history_basis"}
        assert compare(d, game.critic.state_dict()) > 0
        assert game.signature["recipe"] == old.signature["recipe"]
        assert game.loss.cond_ot_weight == old.loss.cond_ot_weight == 1.5
        with s.scaled(1.0) as state:
            assert torch.equal(t(x), plain)
            assert torch.equal(state.prediction, x)
            assert torch.equal(state.history.squeeze(-2), x)
        proof = gradients(game)
        assert proof["nonzero_up_gradients"] == 25 and min(proof["memory_up_rows"]) > 0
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
        assert meta["formulation"] == dual.geometry()
        with loaded.scaled(1.0):
            assert torch.equal(on, t(x))
    finally:
        loaded.close()
    packet = torch.load(path, map_location="cpu", weights_only=True)
    for field, invalid in (
        ("parameters", n),
        ("ema_decay", 0.4),
        ("response_binding", binding.FAMILY),
        ("basis_sha256", "x"),
    ):
        with pytest.raises(ValueError):
            dual.load_history_packet({**packet, "run": {**meta, field: invalid}}, t)
    packet["slider"][prefix + "history_basis"][0, 0] += 0.1
    with pytest.raises(ValueError, match="unverified"):
        dual.load_history_packet(packet, t)
    assert torch.equal(plain, t(x))


def test_new_history_reaches_only_future_layers(binding):
    import probe_joint2_history as probe
    from test_attention_message_slider import MemoryTower

    t = MemoryTower(136).requires_grad_(False)
    s = binding.Joint2Slider(t, torch.eye(136)[:, :128])
    x = torch.randn(1, 4, 136)
    try:
        with torch.no_grad():
            s.message_gains.fill_(0.3)

        def states():
            out = []
            handles = [
                t.layers[i].register_forward_hook(
                    lambda mod, args, result: out.append(result)
                )
                for i in binding.BAND
            ]
            try:
                with s.scaled(1.0):
                    t(x)
                return out
            finally:
                for h in handles:
                    h.remove()

        before = states()
        with probe.refresh(s, "handoff") as events:
            after = states()
            assert events == [11]
        assert all(
            torch.equal(a, b) for a, b in zip(before[:6], after[:6], strict=True)
        )
        assert not torch.equal(before[6], after[6])
        assert torch.equal(before[-1], states()[-1])
    finally:
        s.close()
