import importlib
from pathlib import Path

import pytest
import torch


@pytest.fixture
def teacher(monkeypatch):
    pytest.importorskip("particle_sliders.audio")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    return importlib.import_module("reasoning_teacher")


def test_answer_position_and_raw_option_coordinates(teacher, monkeypatch):
    monkeypatch.setattr(teacher, "LAYER_WIDTH", 6)
    ids = tuple(range(13))
    states = torch.arange(len(ids) * 6).reshape(len(ids), 2, 3)
    choices = torch.tensor([[-1.5, -0.5, 0.5, 1.5]])
    r = dict(
        row=teacher.AudioRow(ids, ids),
        ids=ids,
        offset=3,
        neutral=states,
        target=states + 5,
        neutral_margins=choices,
        target_margins=-choices,
        labels=[11, 12, 13, 14],
    )
    for mode in (
        "rotating",
        "decision",
        "decision-margin",
        "decision-recurrent-margin",
    ):
        data = teacher.DecisionCorpus([r], "test", mode, "cpu")
        example = data.sample(0, 1)
        ordinary = teacher.positions(len(ids), 1, 3)
        indices = (
            ordinary
            if mode == "rotating"
            else (ordinary[0], ordinary[2], len(ids) - 1, len(ids) - 1)
        )
        assert example.indices == indices
        assert torch.equal(
            example.target[0, :24], (states + 5)[list(indices)].flatten()
        )
        assert torch.equal(example.neutral[0, :24], states[list(indices)].flatten())
        if data.with_margins:
            assert torch.equal(example.target[:, 24:], -choices)
            assert torch.equal(data.condition(example)[:, -4:], choices)
        assert tuple(example.target.shape) == data.response_shape


def test_margin_critic_gradients_reach_native_choices_and_each_band_layer(teacher):
    critic = teacher.MarginCritic()
    hidden = 4 * teacher.LAYER_WIDTH
    off = torch.randn(2, 4 * (teacher.LAYER_WIDTH + 4))
    teacher_answer = torch.randn(2, hidden + 4)
    condition = torch.cat((off, torch.randn(2, 4), teacher_answer), 1)
    fake = (teacher_answer + 0.2 * torch.randn_like(teacher_answer)).requires_grad_()
    exact = critic(teacher_answer, condition)
    score = critic(fake, condition)
    assert torch.all(exact > score)
    (gradient,) = torch.autograd.grad(score.sum(), fake)
    assert torch.all(gradient[:, :hidden].reshape(2, 4, 12, -1).abs().sum(-1) > 0)
    assert torch.all(gradient[:, hidden:].abs() > 0)
    assert torch.isfinite(gradient).all()


def test_paired_arc_counts_and_misalignment(teacher):
    paired = importlib.import_module("reasoning_benchmark").paired

    def rows(choices):
        return {
            "items": [
                dict(id=str(i), gold="A", choice=c) for i, c in enumerate(choices)
            ]
        }

    change = paired(rows("AAAABB"), rows("BBAAAB"))
    assert (change["gained"], change["lost"], change["net"]) == (2, 1, 1)
    assert change["exact_paired_two_sided_p"] == 1
    with pytest.raises(ValueError):
        paired(rows("BA"), rows("A"))
