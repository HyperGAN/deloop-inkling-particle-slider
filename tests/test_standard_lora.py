"""Exercise loading a real PEFT adapter without downloading the 19 GB base."""

import json
import sys
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("peft")
from safetensors.torch import save_file
from transformers import PretrainedConfig

ROOT = Path(__file__).resolve().parents[1] / "mini"


@contextmanager
def configured(model, passes, strength):
    assert strength == 0
    old = model.model.config.loop_num_passes
    model.model.config.loop_num_passes = passes
    try:
        yield
    finally:
        model.model.config.loop_num_passes = old


class MiniBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        for kind in ("q_proj", "o_proj"):
            proj = nn.Module()
            proj.linear = nn.Linear(4, 4, bias=False)
            nn.init.eye_(proj.linear.weight)
            setattr(self.self_attn, kind, proj)

    def forward(self, x, blocks, messages=None):
        return self.self_attn.o_proj.linear(self.self_attn.q_proj.linear(x))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = PretrainedConfig()
        self.config.model_type = "inkling2_loop"
        self.config.tie_word_embeddings = False
        self.model = nn.Module()
        self.model.config = self.config
        self.config.loop_num_passes = 3
        self.model.layers = nn.ModuleList(MiniBlock() for _ in range(24))

    def prepare_inputs_for_generation(self, *_args, **kw):
        return kw

    def forward(self, input_ids=None, **_kw):
        x = input_ids
        for p in range(self.config.loop_num_passes):
            for layer in self.model.layers[6:18]:
                x = layer(x, None, messages=None if p == 0 else x)
        return x


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.setitem(
        sys.modules,
        "inkling_deloop",
        SimpleNamespace(
            SPEC={"base": "base", "revision": "pinned"}, configured=configured
        ),
    )
    monkeypatch.delitem(sys.modules, "standard_lora", raising=False)
    try:
        m = import_module("standard_lora")
        base = Tiny().requires_grad_(False).eval()
        config = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "inference_mode": True,
            "bias": "none",
            "r": 16,
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "target_modules": list(m.HOSTS),
            "base_model_name_or_path": "base",
            "revision": "pinned",
        }
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))
        state = {}
        for path in m.HOSTS:
            state[m._key(path, "A")] = torch.eye(16, 4)
            state[m._key(path, "B")] = torch.eye(4, 16) / 256
        save_file(state, tmp_path / "adapter_model.safetensors")
        yield m, base, tmp_path, state
    finally:
        sys.modules.pop("standard_lora", None)


@torch.no_grad()
def test_static_lora_matches_factor_math_and_restores_depth(adapter):
    m, base, path, _ = adapter
    x = torch.ones(1, 1, 4)
    wrapped = m.attach(base, path)
    for d in range(1, 4):
        with m.configured(wrapped, d):
            torch.testing.assert_close(
                wrapped(input_ids=x), x * (1 + 1 / 256) ** (24 * d)
            )
            with m.disabled(wrapped):
                assert torch.equal(wrapped(input_ids=x), x)
        assert not any(p.requires_grad for p in wrapped.parameters())
        assert base.model.config.loop_num_passes == 3
    with m.second_only(wrapped):
        torch.testing.assert_close(wrapped(input_ids=x), x * (1 + 1.5 / 256) ** 24)
    with pytest.raises(RuntimeError, match="abort"), m.second_only(wrapped):
        wrapped(input_ids=x)
        raise RuntimeError("abort")
    assert all(base.get_submodule(k).scaling == {"default": 1} for k in m.HOSTS)
    assert base.model.config.loop_num_passes == 3
    assert not base.model.layers[6]._forward_pre_hooks


@pytest.mark.parametrize(
    "error", ["extra", "wrong", "missing", "badshape", "nonfinite"]
)
def test_regular_loader_rejects_corrupt_or_mixed_artifacts(adapter, error):
    m, base, path, state = adapter
    if error == "extra":
        state["particles"] = torch.zeros(256, 4)
    if error == "missing":
        del state[next(iter(state))]
    if error == "wrong":
        config = path / "adapter_config.json"
        obj = json.loads(config.read_text())
        obj["lora_alpha"] = 8
        config.write_text(json.dumps(obj))
    if error == "badshape":
        state[next(iter(state))] = torch.ones(16, 1)
    if error == "nonfinite":
        state[next(iter(state))][0, 0] = torch.inf
    save_file(state, path / "adapter_model.safetensors")
    with pytest.raises(ValueError):
        m.attach(base, path)
    assert type(base.get_submodule(m.HOSTS[0])) is nn.Linear


@pytest.mark.parametrize("case", ["distinct", "copied", "changed", "extra"])
def test_compare_lora_bytes_without_a_model(adapter, monkeypatch, case):
    m, _, path, state = adapter
    from safetensors import safe_open

    monkeypatch.syspath_prepend(str(ROOT))
    check = import_module("verify_lora")
    source = {}
    for name in m.HOSTS:
        _, _, index, _, role, _ = name.split(".")
        host = f"projections.layer_{index}_{role}"
        source[host + ".down.weight"] = 2 * state[m._key(name, "A")]
        source[host + ".up.weight"] = state[m._key(name, "B")].clone()
    key = "projections.layer_6_q_proj"
    if case == "copied":
        source[key + ".down.weight"] = state[m._key(m.HOSTS[0], "A")]
    if case == "changed":
        source[key + ".up.weight"][1, 1] += 1
    if case == "extra":
        state["particles"] = torch.ones(3, 4)
    save_file(source, path / "source.safetensors")
    save_file(state, path / "new.safetensors")
    with (
        safe_open(path / "source.safetensors", framework="numpy") as old,
        safe_open(path / "new.safetensors", framework="numpy") as new,
    ):
        if case == "distinct":
            assert check.compare(old, new) == (list(m.HOSTS), 24 * 2 * 16 * 4)
        else:
            with pytest.raises(ValueError):
                check.compare(old, new)
