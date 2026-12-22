"""Regression checks for cheap screening and serial prefix reuse."""

import importlib
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn


@pytest.fixture
def shortcuts(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    return importlib.import_module("audit_joint2_shortcuts")


def test_exact_bound_stops_only_when_every_possible_completion_agrees(shortcuts):
    for n in range(1, 8):
        for answers in product((0, 1), repeat=n):
            for target in range(n + 1):
                used, win = shortcuts.first_decision(answers, target)
                assert win == (sum(answers) > target)
                hits = sum(answers[:used])
                if win:
                    assert hits > target
                else:
                    assert hits + (n - used) <= target
                if used > 0:
                    prev = sum(answers[: used - 1])
                    assert prev <= target < prev + n - used + 1
    for answers, target in (([], 0), ([1, 0], -1), ([2], 0), ([0], 3)):
        with pytest.raises(ValueError):
            shortcuts.first_decision(answers, target)


def test_bounds_and_order_restoration(shortcuts):
    pytest.importorskip("particle_sliders.joint2_game")
    gate = importlib.import_module("strict_joint2_gate")
    answers = [{"choice": a, "gold": "A", "id": i} for i, a in enumerate("ABAB")]
    order = [3, 1, 0, 2]
    seen = [answers[i] for i in order]
    decision, partial = gate.summarize(seen[:2], order, 4, 2)
    assert partial is None and not decision["strict_win"] and decision["upper"] == 2
    with pytest.raises(ValueError):
        gate.summarize(seen[:1], order, 4, 2)
    final, complete = gate.summarize(seen, order, 4, 2)
    assert (
        final["first_decidable"] == 2
        and complete["items"] == answers
        and not final["strict_win"]
    )
    better, result = gate.summarize(seen, order, 4, 1)
    assert better["strict_win"] and result == complete


def test_shared_subsets_preserve_ties(shortcuts):
    y = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0]])
    stats = shortcuts.sample_sensitivity(y, (1, 4), draws=5000)
    assert stats["4"]["unique_leader"] == 1.0
    assert stats["1"]["unique_leader"] == pytest.approx(0.5, abs=0.03)
    assert stats["1"]["tie_at_top"] == pytest.approx(0.25, abs=0.03)
    assert stats["1"]["loss"] == pytest.approx(0.25, abs=0.03)
    assert stats == shortcuts.sample_sensitivity(y, (1, 4), draws=5000)


def test_early_order_does_not_read_candidate_answers(shortcuts):
    def q(i, correct, dist=1.0):
        return {
            "id": i,
            "gold": "A",
            "choice": "A" if correct else "B",
            "logits": [0, dist, 0, 0],
        }

    a = [q(0, True), q(1, False, 0.02), q(2, False, 0.2), q(3, False, 0.15)]
    b = [q(0, False), q(1, True), q(2, False), q(3, False)]
    assert shortcuts.ordered_indices(a, b) == [3, 2, 1, 0]
    with pytest.raises(ValueError):
        shortcuts.ordered_indices(a, b[::-1])


@pytest.fixture
def cached(shortcuts):
    pytest.importorskip("inkling2_sliders.paired_runtime")
    pytest.importorskip("particle_sliders.joint2_game")
    return importlib.import_module("resident_joint2_prefix")


def test_prefix_exits_before_the_first_trainable_layer_and_cleans_up(cached):
    class Stop(nn.Module):
        def forward(self, x, b):
            raise AssertionError("entered a layer in the loop")

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = SimpleNamespace(
                config=SimpleNamespace(loop_num_passes=3),
                layers=[Stop() for _ in range(7)],
            )
            self.config = self.model.config

        def forward(self, input_ids, **kw):
            hidden = input_ids.unsqueeze(-1).expand(-1, -1, 2304).bfloat16()
            return self.model.layers[6](hidden, hidden.unsqueeze(-2))

    fake = Model()
    ids = torch.arange(5).reshape(1, 5)
    hidden = cached.prelude(fake, ids)
    assert torch.equal(hidden[:, :, 0], ids) and hidden.is_contiguous()
    assert not fake.model.layers[6]._forward_pre_hooks
    assert cached.tokens_sha(ids) == cached.tokens_sha(ids[0].tolist())


def test_prefix_read_is_tied_to_the_serial_input_and_base(cached, tmp_path):
    path = tmp_path / "state.pt"
    ids = torch.arange(5).reshape(1, 5)
    x = torch.randn(1, 5, 2304, dtype=torch.bfloat16)
    rec = {"ids": ids, "hidden": x, "master": cached.MASTER}
    cached.save(path, rec)
    assert torch.equal(cached.load_entry(path, ids), x)
    with pytest.raises(ValueError):
        cached.load_entry(path, ids.flip(1))
    for kwargs in ({"master": "other"}, {"hidden": x.float()}, {"hidden": x[:, :3]}):
        cached.save(path, {**rec, **kwargs})
        with pytest.raises(ValueError):
            cached.load_entry(path, ids)
