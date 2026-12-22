import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn


@pytest.fixture
def band(monkeypatch):
    pytest.importorskip("particle_sliders.audio")
    folder = Path(__file__).resolve().parents[1] / "experiments" / "inkling-v3"
    monkeypatch.syspath_prepend(str(folder))
    return importlib.import_module("empf_band")


class Block(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(0.03))
        self.is_block_boundary = i % 2 == 0

    def forward(self, hidden, blocks, *, bias):
        return hidden * (1 + self.gain) + blocks.mean(-2) * 0.01 + bias


def test_raw_band_has_native_history_and_gradients(band):
    tower = SimpleNamespace(layers=nn.ModuleList([Block(i) for i in range(24)]))
    runtime = SimpleNamespace(model=SimpleNamespace(model=tower))
    h = torch.tensor([[[2.0], [5.0]]])
    blocks = h.unsqueeze(-2).clone()
    options = {i: {"bias": torch.tensor(i / 100.0)} for i in band.BAND}
    raw = band.band_response(runtime, (h, blocks, options))
    states = []
    for i in band.BAND:
        prev = h
        h = tower.layers[i](prev, blocks, **options[i])
        if tower.layers[i].is_block_boundary:
            blocks = torch.cat((blocks, prev.unsqueeze(-2)), dim=-2)
        states.append(h[:, -1, :])
    assert torch.equal(raw, torch.cat(states, dim=-1))
    params = [tower.layers[i].gain for i in band.BAND]
    grads = torch.autograd.grad(raw[:, -1].sum(), params)
    ref = torch.autograd.grad(states[-1].sum(), params)
    assert all(
        g.count_nonzero() and torch.equal(g, r) for g, r in zip(grads, ref, strict=True)
    )


def test_fresh_and_historical_formulations(band, tmp_path):
    trainer = importlib.import_module("run_empf")
    assert trainer.resolve_formulation(tmp_path) == "paired"
    arm = tmp_path / "stock"
    arm.mkdir()
    (arm / "signature.json").write_text(
        json.dumps({"backend": {"family": "inkling-deloop-band-empf"}})
    )
    assert trainer.resolve_formulation(tmp_path) == "legacy"
    with pytest.raises(ValueError, match="already contains legacy"):
        trainer.resolve_formulation(tmp_path, "paired")
