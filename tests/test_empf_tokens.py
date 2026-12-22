import importlib
from pathlib import Path

import pytest
import torch


@pytest.fixture
def tokens(monkeypatch):
    pytest.importorskip("particle_sliders.audio")
    folder = Path(__file__).resolve().parents[1] / "experiments" / "inkling-v3"
    monkeypatch.syspath_prepend(str(folder))
    return importlib.import_module("empf_tokens")


def test_rotating_positions_cover_the_entire_native_text(tokens):
    from collections import Counter

    for length in (1, 2, 3, 4, 7, 24, 56, 61):
        counts = Counter(
            i for visit in range(length) for i in tokens.positions(length, visit, 937)
        )
        assert counts == dict.fromkeys(range(length), tokens.POSITIONS)


@pytest.mark.parametrize("layerwise", (True, False))
def test_critic_consumes_each_token_and_layer(tokens, monkeypatch, layerwise):
    monkeypatch.setattr(tokens, "WIDTH", 3)
    monkeypatch.setattr(tokens, "BAND", (6, 7, 8))
    monkeypatch.setattr(tokens, "LAYER_WIDTH", 9)
    critic = tokens.TokenCritic(layerwise)
    x = torch.randn(2, tokens.POSITIONS * 9, requires_grad=True)
    c = torch.randn(2, tokens.POSITIONS * 13)
    scores = critic(x, c)
    (g,) = torch.autograd.grad(scores.sum(), x)
    assert scores.shape == (2,)
    assert torch.all(g.reshape(2, tokens.POSITIONS, 3, 3).abs().sum(-1) > 0)


def test_teacher_pair_score_has_its_maximum_at_the_matched_state(tokens):
    module = importlib.import_module("empf_teacher_critic")
    critic = module.TeacherPairCritic(layers=2, width=8, tile=4)
    batch, width = 3, tokens.POSITIONS * 16
    teacher = torch.randn(batch, width)
    frozen = torch.randn(batch, tokens.POSITIONS * 20)
    condition = torch.cat((frozen, teacher), dim=1)
    delta = torch.randn_like(teacher, requires_grad=True)
    match = critic(teacher, condition)
    nearby = critic(teacher + delta, condition)
    far = critic(teacher + 2 * delta, condition)
    assert torch.all(match > nearby)
    assert torch.all(nearby > far)
    assert torch.allclose(nearby, critic(teacher - delta, condition), atol=1e-6)
    gradient = torch.autograd.grad(nearby.sum(), delta)[0]
    assert torch.all((gradient * delta).sum(1) < 0)
    assert torch.all(critic(teacher.roll(1, 0), condition) < match)

    # EMPF differentiates the critic's input gradient. Very large native
    # activations must retain finite second derivatives in each signed tail.
    extreme = (1000 * delta.detach()).requires_grad_(True)
    score = critic(teacher + extreme, condition).sum()
    first = torch.autograd.grad(score, extreme, create_graph=True)[0]
    second = torch.autograd.grad(
        first.square().sum(), tuple(critic.parameters()), allow_unused=True
    )
    assert all(v is None or v.isfinite().all() for v in second)


def test_inference_strength_extrapolation_restores_each_native_lora_scale(tokens):
    from types import SimpleNamespace

    search = importlib.import_module("search_checkpoint_alpha")
    hosts = {"q": SimpleNamespace(scale=1.0), "o": SimpleNamespace(scale=0.75)}
    slider = SimpleNamespace(projections=hosts)
    with pytest.raises(RuntimeError):
        with search.binding(slider, "once", 1500) as gain:
            assert [p.scale * gain for p in hosts.values()] == [1.5, 1.125]
            raise RuntimeError("test early exit")
    assert [p.scale for p in hosts.values()] == [1.0, 0.75]
    with search.binding(slider, "once", 750) as gain:
        assert gain == 0.75
        assert [p.scale for p in hosts.values()] == [1.0, 0.75]


def test_alpha_objectives_and_ties_do_not_read_arc_test_answers(tokens):
    search = importlib.import_module("search_checkpoint_alpha")
    rows = {
        point: {
            "point": point,
            "dev48": {"correct": correct},
            "latent": {"mean_band_mse": mse},
        }
        for point, correct, mse in ((750, 22, 3.0), (1250, 22, 2.0), (1000, 21, 1.0))
    }
    assert search.selected(rows) == {"validation_accuracy": 750, "latent_mse": 1000}
