"""Pure scheduling checks. Accelerator equivalence is measured on the real checkpoints."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from deloop_inkling import native_inkling


@pytest.fixture
def fast(monkeypatch):
    pytest.importorskip("particle_sliders.joint2_game")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    return importlib.import_module("fast_joint2_metrics")


def test_prefix_cleanup_after_failure(fast):
    host = SimpleNamespace(hidden=None)
    h = object()
    with pytest.raises(ValueError, match="enabled gradients"), fast.activate(host, h):
        pass
    with (
        torch.no_grad(),
        pytest.raises(RuntimeError, match="stopped"),
        fast.activate(host, h),
    ):
        assert host.hidden is h
        with pytest.raises(ValueError, match="active prefix"), fast.activate(host, h):
            pass
        raise RuntimeError("stopped")
    assert host.hidden is None


def test_only_interim_metrics_can_use_batch_path(fast):
    calls = []
    result = {"strength": 1.0}

    def custom(*args):
        calls.append(len(args))
        assert not torch.is_grad_enabled()
        return result

    def one(strengths):
        return native_inkling.sweep(None, None, None, None, strengths=strengths)

    with native_inkling.interim_metrics(custom):
        assert one((1.0,)) == [result]
        for strengths in ((0.0,), (0.0, 1.0), native_inkling.STRENGTHS):
            with pytest.raises(AttributeError):
                one(strengths)
        with (
            native_inkling.interim_metrics(lambda *args: None),
            pytest.raises(AttributeError),
        ):
            one((1.0,))
        assert one((1.0,)) == [result]
    with pytest.raises(AttributeError):
        one((1.0,))
    assert calls == [4, 4]


def test_scheduled_raws_are_serial(fast):
    app = importlib.import_module("screen_joint2_combined")
    exact = {i for i in range(1, 897) if app.serial_step(i)}
    assert {112, 200, 224, 400, 448, 600, 672, 800, 896} <= exact
    assert {i for i in exact if i <= 112} == {28, 56, 84, 112}
    assert len(exact) == 36


def test_length_groups_bound_memory_without_dropping_rows(fast):
    group = importlib.import_module("screen_joint2_arc").batches
    lengths = [1, 5, 9, 2, 8, 4, 8, 40, 1]
    batches = list(group(lengths, cap=20, width=3))
    assert [i for b in batches for i in b] == sorted(
        range(len(lengths)), key=lengths.__getitem__
    )
    assert all(
        1 <= len(b) <= 3 and (len(b) == 1 or len(b) * max(lengths[i] for i in b) <= 20)
        for b in batches
    )
    with pytest.raises(ValueError):
        list(group([1, 2, 0]))


def test_early_recheck_does_not_hide_confident_flips(fast):
    screen = importlib.import_module("recheck_joint2_arc")

    def result(choice, values):
        return [
            {"id": str(i), "gold": "A", "choice": choice, "logits": logits}
            for i, logits in enumerate(values)
        ]

    quick = screen.outcome(result("B", [[0, 5, 0, 0], [0, 6, 0, 0]]))
    exact = screen.outcome(result("A", [[1, 0, 0, 0], [1, 0, 0, 0]]))
    check = screen.archive_recheck(quick, exact)
    assert check["serial_needed"] == 1
    assert len(check["before"]["flips"]) == 2
    assert check["after"]["flips"] == [{"id": "1", "margin": 6}]
    prior = {"rotated": 100, "fixed": 100, "content": 98}
    later = {"rotated": 103, "fixed": 95, "content": 99}
    assert screen.selection_stability(prior, later) == {
        "either_tied": 1,
        "disagree": 1,
        "same_order": 1,
    }
