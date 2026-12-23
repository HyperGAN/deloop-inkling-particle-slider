"""Load the standalone standard LoRA on Inkling's text tower with PEFT.

No particle adapter, feedback predictor, teacher activations or training
package is needed for inference. Strength 1 already includes the calibrated
source strength. Keep it fixed throughout a forward for the main comparison.
"""

import json
from contextlib import contextmanager
from pathlib import Path

import inkling_deloop as ink
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
HOSTS = tuple(
    f"model.layers.{i}.self_attn.{role}_proj.linear"
    for i in range(6, 18)
    for role in ("q", "o")
)
DEFAULT = HERE / "standard-lora"


def _key(name, part):
    return f"base_model.model.{name}.lora_{part}.weight"


def factors(model, folder):
    """Check the two PEFT files, including the exact layer list and rank."""
    folder = Path(folder)
    conf = json.loads((folder / "adapter_config.json").read_text())
    if conf != {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "bias": "none",
        "r": 16,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "target_modules": list(HOSTS),
        "base_model_name_or_path": ink.SPEC["base"],
        "revision": ink.SPEC["revision"],
    }:
        raise ValueError("Expected the deloop-inkling-mini rank-16 text LoRA")
    device = next(model.parameters()).device
    data = load_file(folder / "adapter_model.safetensors", device=str(device))
    if set(data) != {_key(name, part) for name in HOSTS for part in ("A", "B")}:
        raise ValueError("Expected exactly 24 ordinary PEFT factor pairs")
    for name in HOSTS:
        host = model.get_submodule(name)
        a, b = (data[_key(name, v)] for v in ("A", "B"))
        if (
            type(host) is not torch.nn.Linear
            or a.shape != (16, host.in_features)
            or b.shape != (host.out_features, 16)
            or any(
                t.dtype != torch.float32 or not torch.isfinite(t).all().item()
                for t in (a, b)
            )
        ):
            raise ValueError(f"Invalid LoRA target or factors for {name}")
    return data


def attach(model, folder=DEFAULT, *, expected=None):
    """Attach a single standard adapter to a fresh, frozen Inkling text model."""
    from peft import PeftModel, get_peft_model_state_dict

    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(
            "Provide the standard-lora folder containing the two PEFT files."
        )
    if expected is not None:
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            ink.checked(folder / f, expected[f])
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError(
            "Use a fresh frozen model returned by inkling_deloop.load_base"
        )
    reference = factors(model, folder)
    peft = PeftModel.from_pretrained(
        model, str(folder), is_trainable=False, local_files_only=True
    )
    peft.eval().requires_grad_(False)
    saved = get_peft_model_state_dict(peft, save_embedding_layers=False)
    if (
        peft.get_base_model() is not model
        or set(saved) != set(reference)
        or not all(
            v.dtype == reference[k].dtype and torch.equal(v, reference[k])
            for k, v in saved.items()
        )
    ):
        raise ValueError("PEFT did not load every factor exactly")
    return peft


@contextmanager
def disabled(peft):
    """Restore the frozen inference state when PEFT reactivates the adapter."""
    if (
        torch.is_grad_enabled()
        or peft.training
        or any(p.requires_grad for p in peft.parameters())
    ):
        raise ValueError("Expected a frozen inference-only adapter")
    try:
        with peft.disable_adapter():
            yield
    finally:
        # PEFT 0.22 can re-enable gradients on active LoRA factors on exit.
        peft.requires_grad_(False)


@contextmanager
def configured(peft, depth):
    """Select depth only. PEFT applies the same LoRA on every native pass."""
    if torch.is_grad_enabled() or peft.training or depth not in (1, 2, 3):
        raise ValueError("Use torch.no_grad() with an evaluation model and depth 1–3")
    base = peft.get_base_model()
    with ink.configured(base, passes=depth, strength=0):
        yield


@contextmanager
def second_only(peft):
    """Secondary two-pass experiment only. Set PEFT scales to 0 then 1.5."""
    base = peft.get_base_model()
    layers = [base.get_submodule(name) for name in HOSTS]
    if any(dict(layer.scaling) != {"default": 1.0} for layer in layers):
        raise ValueError("Expected a single unit-scale LoRA")
    calls = 0

    def enter(_module, args, kwargs):
        nonlocal calls
        previous = args[2] if len(args) == 3 else kwargs.get("messages")
        if (previous is not None) != bool(calls % 2):
            raise ValueError("Unexpected pass order")
        for layer in layers:
            layer.set_scale("default", 1.5 if calls % 2 else 0.0)
        calls += 1

    with (
        configured(peft, 2),
        base.model.layers[6].register_forward_pre_hook(enter, with_kwargs=True),
    ):
        try:
            yield
            if not calls or calls % 2:
                raise ValueError("Incomplete two-pass experiment")
        finally:
            for layer in layers:
                layer.set_scale("default", 1.0)
