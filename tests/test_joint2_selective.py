"""The adaptive path must make its decision using only four scores."""

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture()
def route(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "experiments/inkling-v3")
    )
    monkeypatch.setitem(
        sys.modules,
        "inkling_deloop",
        SimpleNamespace(BAND=range(6, 18), LETTERS="ABCD"),
    )
    monkeypatch.delitem(sys.modules, "joint2_selective", raising=False)
    try:
        yield import_module("joint2_selective")
    finally:
        sys.modules.pop("joint2_selective", None)


@pytest.mark.parametrize("pct", [5, 10, 20, 30])
def test_margin_is_inclusive_and_order_independent(route, pct):
    threshold = route.CUTS[pct]
    assert route.decide([-2, threshold, 0, -100], pct) == (threshold, True)
    assert route.decide([0, -2, -90, threshold + 0.01], pct)[1] is False
    assert route.decide([3, 3, 2, 2], pct) == (0, True)
    assert route.decide([10, 5, 6, 7], pct) == route.decide([7, 10, 5, 6], pct)


@pytest.mark.parametrize(
    "scores,pct",
    [
        ([0, 1, 2], 20),
        ([0, 1, 2, 3, 4], 20),
        ([0, 1, 2, float("inf")], 20),
        ([0, 1, float("nan"), 2], 20),
        ([0, 1, 2, 3], 50),
    ],
)
def test_bad_input_is_rejected(route, scores, pct):
    with pytest.raises(ValueError):
        route.decide(scores, pct)


def test_no_stale_cache_or_duplicate_state(route):
    prefix = route.Prefix()
    with pytest.raises(ValueError, match="uncached"):
        prefix.capture_layer(None, (), {"cache": object()}, idx=6)
    original = {"cache": None, "cache_offset": 18}
    prefix.capture_layer(None, ("h", "b"), {}, idx=6)
    prefix.capture_layer(None, ("h", "b", "m"), original, idx=6)
    original["cache_offset"] = 0
    assert prefix.initial == ("h", "b")
    assert prefix.arguments[6]["cache_offset"] == 18
    prefix.capture_messages(None, ("history", "memory", 0))
    with pytest.raises(ValueError, match="first-pass"):
        prefix.capture_messages(None, ("other", "x", 0))
    with pytest.raises(ValueError, match="repeated"):
        prefix.capture_layer(None, ("h", "b", "m"), {}, idx=6)
    assert route.Prefix().arguments == {}


@torch.no_grad()
def test_native_replay_discards_the_adapted_path(route):
    # A synthetic integer trace checks restart points, message origin, and block counts.
    calls = []
    memory = []

    def fake_layer(index):
        def f(h, b, *messages, cache_offset=None):
            calls.append((index, cache_offset, h.item()))
            if index < 18:
                assert messages and cache_offset in (18, 30)
                return h + messages[0]
            assert not messages and cache_offset is None
            return h + 1

        f.is_block_boundary = index in (6, 12, 18)
        return f

    def receive(blocks, hidden, offset):
        memory.append((blocks.item(), hidden.item(), offset))
        return hidden

    model = SimpleNamespace(
        training=False,
        model=SimpleNamespace(
            config=SimpleNamespace(loop_num_passes=3),
            layers=[fake_layer(i) for i in range(24)],
            message_input=receive,
            final_input=lambda b, h: (h,),
            norm=lambda x: x,
        ),
        lm_head=lambda x: x,
        logit_softcap=lambda x: x,
    )
    initial = torch.ones(1, 1, 1)
    history = (initial * 4).unsqueeze(-2)
    prefix = route.Prefix(
        (initial, initial.unsqueeze(-2)),
        (history, initial * 2),
        {i: ({"cache_offset": 18} if i < 18 else {}) for i in range(6, 24)},
    )
    result = prefix.finish_native(model)
    assert [i for i, _, _ in calls] == list(range(6, 18)) * 2 + list(range(18, 24))
    assert [v for _, v, _ in calls] == [18] * 12 + [30] * 12 + [None] * 6
    assert calls[0][2] == calls[12][2] == 1
    assert memory == [(4, 2, i) for i in range(12)] + [(13, 25, i) for i in range(12)]
    assert result.item() == 307
    model.model._joint2_active = True
    with pytest.raises(ValueError, match="clean native"):
        prefix.finish_native(model)
