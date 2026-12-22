"""The paired data intervention must not change the target or expose answer keys."""

import importlib
from pathlib import Path

import pytest
import torch


@pytest.fixture
def combined(monkeypatch):
    pytest.importorskip("particle_sliders.joint2_game")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    return importlib.import_module("run_joint2_combined")


def test_combined_unlabeled_and_deterministic(combined, monkeypatch):
    monkeypatch.setattr(combined, "N", 2)
    rows = [{"id": str(i)} for i in range(4)]
    spans = {str(i): {"bounds": [33, 53, 97, 102], "offset": i} for i in range(4)}
    plan = combined.combined_table(rows, spans)
    assert plan["visits_in_budget"] == 2
    assert plan == combined.combined_table(rows, dict(reversed(list(spans.items()))))
    for table in plan["tables"]:
        assert len(set(table[0] + table[1])) == 7
        assert len(set().union(*table)) == 13
        for q, a, b, end in table:
            assert 33 <= q < 53 <= a < b < 97 and end == 101
    with pytest.raises(ValueError, match="wrong combined pool"):
        combined.combined_table(rows[:3] + rows[:1], spans)
    with pytest.raises(ValueError, match="wrong combined pool"):
        combined.combined_table(rows[:3] + [dict(rows[3], answerKey="A")], spans)


def test_overlap_uses_absolute_positions_and_exact_values(combined):
    def packet(pos):
        return {
            "ids": list(range(10)),
            "question_id": "row",
            "labels": [0, 1, 2, 3],
            "teacher_passes": 3,
            "master": "master",
            "entry": [torch.arange(3)],
            "target_margins": torch.arange(4),
            "locations": pos,
            **{
                key: torch.tensor(pos)[:, None]
                for key in ("target", "neutral", "loop_memory")
            },
        }

    a, b = packet([1, 3, 9]), packet([3, 4, 6, 7, 9])
    assert combined.validate_overlap(a, b) == 2
    with pytest.raises(ValueError, match="decision state"):
        combined.validate_overlap(a, packet([3, 4, 7]))
    b["loop_memory"][0, 0] += 1
    with pytest.raises(ValueError, match="loop_memory"):
        combined.validate_overlap(a, b)
    a["target_margins"][0] += 1
    with pytest.raises(ValueError, match="answer mismatch"):
        combined.validate_overlap(a, b)


def test_option_shift_tracks_text_separately_from_predicted_letters(combined):
    transfer = importlib.import_module("probe_joint2_transfer")
    original = {
        "question": "A question?",
        "choices": {"label": list("1234"), "text": list("wxyz")},
        "answerKey": "1",
    }
    assert transfer.eligible(original)
    moved = transfer.shift(original)
    assert moved["choices"]["text"] == list("xyzw")
    assert moved["choices"]["label"].index("1") == 3
    assert original["choices"]["text"] == list("wxyz")
    assert not transfer.eligible(dict(original, question="Both A and C"))
    assert not transfer.eligible(dict(original, question="None of the above"))
    first = transfer.outcome(
        [
            {"id": "1", "gold": "A", "choice": "A"},
            {"id": "2", "gold": "A", "choice": "A"},
        ]
    )
    second = transfer.outcome(
        [
            {"id": "1", "gold": "D", "choice": "D"},
            {"id": "2", "gold": "D", "choice": "A"},
        ]
    )
    linked = transfer.compare_rotation(first, second)
    assert linked["same_letter"] == linked["same_content"] == 1
    assert linked["paired"]["lost"] == 1
    with pytest.raises(ValueError, match="moved answer"):
        transfer.compare_rotation(first, first)


def test_report_uses_paired_questions_and_factorial_difference(combined):
    report = importlib.import_module("report_joint2_content")

    def example(choice):
        return [{"id": str(i), "choice": v, "gold": "A"} for i, v in enumerate(choice)]

    student, control = example("AAAA"), example("ABBB")
    comparison = report.paired_interval(student, control)
    assert comparison["gained"] == comparison["net"] == 3
    assert comparison["lost"] == 0 and comparison["p"] == 0.25
    assert report.paired_interval(student, student)["hi"] == 0.0
    assert (
        report.interaction(
            {
                "combined": student,
                "mixed": control,
                "data896": control,
                "rotated": student,
            }
        )["net"]
        == 6
    )
    with pytest.raises(ValueError, match="mismatched pairs"):
        report.paired_interval(student, list(reversed(control)))
