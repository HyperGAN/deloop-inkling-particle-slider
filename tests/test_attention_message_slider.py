import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        for role in ("q", "o", "k", "v"):
            projection = nn.Module()
            projection.linear = nn.Linear(width, width, bias=False)
            setattr(self, role + "_proj", projection)


class DummyLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.self_attn = Attention(width)


class DummyTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(DummyLayer(5) for _ in range(24))


class MessageGate(nn.Module):
    def forward(self, hidden, message):
        return hidden * 1.125 + message * 0.25


class MemoryController(nn.Module):
    def norm(self, x):
        return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()

    def forward(self, history, prediction, index):
        return self.norm(history + prediction.unsqueeze(-2)).expand(-1, -1, 4, -1)


class MemoryLayer(DummyLayer):
    def __init__(self, width):
        super().__init__(width)
        for role in ("q", "k", "v", "mlp"):
            self.add_module(role + "_message_gate", MessageGate())

    def forward(self, hidden, blocks, messages=None):
        if messages is not None:
            for i, role in enumerate(("q", "k", "v", "mlp")):
                hidden = getattr(self, role + "_message_gate")(
                    hidden, messages[:, :, i]
                )
        return hidden + self.self_attn.o_proj.linear(
            self.self_attn.q_proj.linear(hidden)
        )


class MemoryTower(nn.Module):
    def __init__(self, width=5):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=width, loop_num_passes=1)
        self.layers = nn.ModuleList(MemoryLayer(width) for _ in range(24))
        self.message_input = MemoryController()

    def forward(self, x, *, native_messages=False):
        blocks = x.unsqueeze(-2)
        for i in range(6, 18):
            if native_messages:
                x = self.layers[i](x, blocks, self.message_input(blocks, x, i))
            else:
                x = self.layers[i](x, blocks)
        return x


def test_key_value_branches_preserve_existing_attention_initialization(monkeypatch):
    pytest.importorskip("inkling2_sliders.paired_runtime")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    experiment = importlib.import_module("attention_message_slider")
    tower = DummyTower().requires_grad_(False)
    hosts = (
        tower.layers[6].self_attn,
        tower.layers[17].self_attn,
        tower.layers[18].self_attn,
    )
    x = torch.randn(1, 4, 5)
    base = hosts[0].k_proj.linear(x)
    torch.manual_seed(19)
    original = experiment.Slider(tower, experiment.BAND)
    state = {
        name: value.detach().clone() for name, value in original.state_dict().items()
    }
    next_draw = torch.rand(5)
    original.close()
    torch.manual_seed(19)
    slider = experiment.AttentionMessageSlider(tower, ("k", "v"))
    try:
        assert len(slider.projections) == 48
        assert torch.equal(next_draw, torch.rand(5))
        current = slider.state_dict()
        assert all(torch.equal(current[key], value) for key, value in state.items())
        assert not any(p.requires_grad for p in tower.parameters())
        assert getattr(hosts[1].v_proj.linear, "_inkling_slider", None) is slider
        assert not hasattr(hosts[2].k_proj.linear, "_inkling_slider")
        with slider.scaled(1.0):
            assert torch.equal(hosts[0].k_proj.linear(x), base)
        projection = slider.projections["layer_6_k_proj"]
        with torch.no_grad():
            projection.lora_up.weight.fill_(1.0)
        with slider.scaled(1.0):
            out = hosts[0].k_proj.linear(x)
            assert not torch.equal(out, base)
            (gradient,) = torch.autograd.grad(out.square().sum(), (slider.particles,))
            assert torch.isfinite(gradient).all() and gradient.count_nonzero()
        with slider.scaled(0.0):
            assert torch.equal(hosts[0].k_proj.linear(x), base)
    finally:
        slider.close()
    assert torch.equal(hosts[0].k_proj.linear(x), base)
    assert not hasattr(hosts[1].v_proj.linear, "_inkling_slider")


def test_memory_passthrough_retains_native_messages_and_allows_first_step_gradients(
    monkeypatch, tmp_path
):
    pytest.importorskip("inkling2_sliders.paired_runtime")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    experiment = importlib.import_module("loop_exit_memory_slider")
    torch.manual_seed(18)
    tower = MemoryTower().requires_grad_(False)
    x = torch.randn(1, 4, 5)
    plain = tower(x)
    teacher = tower(x, native_messages=True)
    slider = experiment.LoopExitMemorySlider(tower)
    try:
        with slider.scaled(1.0) as memory:
            fresh = tower(x)
            assert torch.equal(fresh, plain)
            assert torch.equal(memory.prediction, x)
            (fresh.square().mean() + (memory.prediction - 1).square().mean()).backward()
            assert slider.message_gains.grad.count_nonzero() == 12
            assert len(slider.projections) == 25
            assert all(
                p.lora_up.weight.grad.count_nonzero()
                for p in slider.projections.values()
            )
            with slider.scaled(0.0):
                assert torch.equal(tower(x, native_messages=True), teacher)
        with torch.no_grad():
            slider.message_gains.fill_(0.6)
        with slider.scaled(1.0):
            trained = tower(x).detach()
            assert not torch.equal(trained, plain)
        with slider.scaled(0.0):
            assert torch.equal(tower(x), plain)
            assert torch.equal(tower(x, native_messages=True), teacher)
        assert all(p.grad is None for p in tower.parameters())
        raw = tmp_path / "memory.pt"
        torch.save(
            {
                "run": {
                    "weights_sha256": experiment.MASTER,
                    "response_binding": experiment.MEMORY_FAMILY,
                    "targets": slider.names,
                },
                "slider": slider.state_dict(),
            },
            raw,
        )
    finally:
        slider.close()
    assert torch.equal(tower(x), plain)
    restored, _ = experiment.load_loop_exit_memory_checkpoint(raw, tower)
    try:
        with restored.scaled(1.0):
            assert torch.equal(tower(x), trained)
    finally:
        restored.close()


def test_aligned_memory_starts_at_identity_and_keeps_the_frozen_output_span(
    monkeypatch,
):
    pytest.importorskip("inkling2_sliders.paired_runtime")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    experiment = importlib.import_module("aligned_loop_memory_slider")
    torch.manual_seed(23)
    width = 72
    tower = MemoryTower(width).requires_grad_(False)
    x = torch.randn(1, 3, width)
    stock = tower(x)
    directions = torch.eye(width)[:, :64].contiguous()
    slider = experiment.AlignedLoopMemorySlider(tower, directions)
    try:
        projection = slider.projections["loop_exit_memory"]
        with slider.scaled(1.0) as memory:
            fresh = tower(x)
            assert torch.equal(stock, fresh)
            assert torch.equal(memory.prediction, x)
            (fresh.square().mean() + (memory.prediction - 1).square().mean()).backward()
            assert projection.lora_up.weight.grad.count_nonzero()
        assert projection.directions.grad is None
        with torch.no_grad():
            projection.lora_up.weight.fill_(0.005)
        with slider.scaled(1.0):
            predicted = projection(x)
        assert not torch.equal(predicted[:, :, :64], x[:, :, :64])
        assert torch.equal(predicted[:, :, 64:], x[:, :, 64:])
        with slider.scaled(0.0):
            assert torch.equal(tower(x), stock)
    finally:
        slider.close()
