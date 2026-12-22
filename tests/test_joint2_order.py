"""Signed margin ordering cannot turn a losing student into a winning one."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def effort(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    return importlib.import_module("margin_order_joint2")


def make(values):
    return [
        {
            "gold": "B",
            "choice": "B" if v > 0 else "A",
            "id": f"row-{j}",
            "logits": [0.0, v, -7.0, -9.0],
        }
        for j, v in enumerate(values)
    ]


def test_rank_prior_models_without_using_candidate(effort):
    a = make([1, -2, 7, -6])
    b = make([9, -8, 4, 1])
    c = make([5, -7, 11, 2])
    order = effort.orders({"first": a, "second": b}, c, "first")
    assert order["mean_margin"] == [1, 3, 0, 2]
    assert effort.margin(make([-100])[0]) == -100
    with pytest.raises(ValueError):
        effort.orders({"first": a, "second": b[::-1]}, c, "first")
    with pytest.raises(ValueError):
        effort.margin(dict(a[0], choice="A"))
    with pytest.raises(ValueError):
        effort.margin(dict(a[0], logits=[0.0, float("inf"), -1.0, 0.0]))


def test_racing_always_finishes_a_possible_winner(effort):
    a = make([1, 1, 1, -6])
    assert effort.trial(a, 1, [0, 1, 2, 3]) == {"seen": 4, "leader_beaten": True}
    assert effort.trial(a, 3, [3, 2, 1, 0]) == {"seen": 1, "leader_beaten": False}
    with pytest.raises(ValueError):
        effort.trial(a, 3, [3, 2, 1, 1])


def test_bounded_then_full_reads_each_serial_answer_once(effort, monkeypatch, tmp_path):
    pytest.importorskip("particle_sliders.joint2")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    import ordered_joint2_trial as runner
    from probe_joint2_transfer import outcome

    monkeypatch.setattr(effort, "DEST", tmp_path)
    monkeypatch.setattr(effort, "read_order", lambda rows, raw: [2, 3, 1, 0])
    (tmp_path / "order.json").write_text("{}")
    raw = tmp_path / "RAW.pt"
    raw.write_bytes(b"fake checkpoint")
    reference = make([1, 1, 1, -6])
    scores = make([1, -3, -4, 2])
    seen = []

    def predict(i):
        seen.append(i)
        return scores[i]

    args = (reference, raw, outcome(reference), tmp_path / "probe", predict)
    decision, result = runner.evaluate_one_by_one(*args, finish=False)
    assert result is None and seen == [2] and decision["upper"] == 3
    full, records = runner.evaluate_one_by_one(*args, finish=True)
    assert records == outcome(scores) and full["complete"] and not full["strict_win"]
    assert seen == [2, 3, 1, 0]


def test_matched_screen_uses_same_step_margin_and_keeps_winners(effort):
    pytest.importorskip("particle_sliders.joint2")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    from matched_joint2_screen import bounded
    from probe_joint2_transfer import outcome

    control = outcome(make([0.5, 1, -8.0, -2.0, 0.1]))
    trial = make([1.0, 1.0, -2.0, -3.0, 1.0])
    hits = []

    def fetch(i):
        hits.append(i)
        return trial[i]

    record, result = bounded(control, fetch)
    assert hits == [2, 3] and result is None and record["upper"] == 3
    hits.clear()
    trial[:] = make([1.0, 1.0, 1.0, -3.0, 1.0])
    record, result = bounded(control, fetch)
    assert hits == [2, 3, 4, 0, 1] and result == outcome(trial)
    assert record["strict_win"] and record["complete"]
