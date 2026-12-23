"""Run a single frozen Joint2 slider at independently specified native depths.

Only the first traversal may predict memory. The next two receive Inkling's
real preceding history. This is inference, with no ParticleGAN trainer loaded.
"""

import hashlib
import json
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import inkling_deloop as ink
import torch
import two_pass as tp
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / "plora.json").read_text())
DIGEST = "d80314164a06c85f2d1c562ef00bbd92d1ce077c0f365c8fe2fc93fa8d946ccd"
FILENAME = "deloop-inkling-mini.safetensors"


def load_adapter(model):
    """Read the complete PLoRA checkpoint. The base, critic and optimizer are excluded."""
    if (
        META["sha256"] != DIGEST
        or META["file"] != FILENAME
        or META["base_sha256"] != ink.SPEC["base_sha256"][ink.SHARD]
        or META["base_revision"] != ink.SPEC["revision"]
    ):
        raise ValueError("Expected the Inkling Unbound v3 PLoRA release")
    path = ROOT / FILENAME
    if path.stat().st_size != META["bytes"]:
        raise ValueError(
            "Different checkpoint size. Download the full SafeTensors file."
        )
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError(
                "Wrong adapter checksum. Use the file listed in plora.json."
            )
    state = load_file(path, device=str(next(model.parameters()).device))
    if (
        len(state) != 272
        or sum(x.numel() for x in state.values()) != 3065988
        or any(t.dtype != torch.float32 for t in state.values())
    ):
        raise ValueError("Unexpected PLoRA state")
    return state


def schedule(strengths):
    if not isinstance(strengths, (list, tuple)) or not 1 <= len(strengths) <= 3:
        raise ValueError("One strength per traversal, up to three")
    if any(type(x) not in (float, int) or not 0 <= x <= 1 for x in strengths):
        raise ValueError("All strengths must be finite and in [0,1]")
    return tuple(float(x) for x in strengths)


def coefficients(state, strengths):
    gains = state[ink.MEMORY + ".message_gains"].tanh()
    return tuple(
        alpha * gains
        if not i
        else (gains if alpha == 1 else torch.lerp(torch.ones_like(gains), gains, alpha))
        for i, alpha in enumerate(schedule(strengths))
    )


@contextmanager
def configured(model, state, strengths):
    if torch.is_grad_enabled():
        raise ValueError("Use torch.no_grad()")
    weights = schedule(strengths)
    tower = model.model
    depth = len(weights)
    if weights[0] and ink.MEMORY + ".history_basis" not in state:
        raise ValueError("Both heads required to modify pass 1")
    blend = coefficients(state, weights)
    current = 0
    pair = None
    stats = {"layers": 0, "gates": 0, "predictions": 0, "native": 0, "q_o": 0}

    def start(_module, args, kwargs, *, i):
        nonlocal current, pair
        current, offset = divmod(stats["layers"] % (12 * depth), 12)
        native = args[2] if len(args) == 3 else kwargs.get("messages")
        if (
            i != 6 + offset
            or (native is not None) != bool(current)
            or tower.config.loop_num_passes != depth
        ):
            raise ValueError("Wrong native pass, order or history")
        stats["layers"] += 1
        if current:
            stats["native"] += 1
            pair = None
            return None
        if not weights[0]:
            return None
        if offset == 0:
            h, blocks = args
            history = tp._history(state, h, weights[0])
            full = torch.cat((blocks, h.unsqueeze(-2), history.unsqueeze(-2)), dim=-2)
            pair = full[..., -1:, :], ink._predict_memory(state, h, weights[0])
            stats["predictions"] += 1
        return args, {**kwargs, "messages": tower.message_input(*pair, offset)}

    def projection(_module, args, result, *, name):
        s = weights[current]
        if not s:
            return None
        stats["q_o"] += 1
        return result + ink._branch(state, name, args[0], s).to(result.dtype)

    def gate(_module, args, result, *, offset):
        stats["gates"] += 1
        if not weights[current]:
            return None
        return torch.lerp(args[0].float(), result.float(), blend[current][offset]).to(
            result.dtype
        )

    with ink.configured(model, passes=depth, strength=0), ExitStack() as stack:
        for i in ink.BAND:
            layer = tower.layers[i]
            stack.enter_context(
                layer.register_forward_pre_hook(partial(start, i=i), with_kwargs=True)
            )
            for name in ("q_proj", "o_proj"):
                host = getattr(layer.self_attn, name).linear
                stack.enter_context(
                    host.register_forward_hook(
                        partial(projection, name=f"projections.layer_{i}_{name}")
                    )
                )
            for role in ("q", "k", "v", "mlp"):
                host = getattr(layer, role + "_message_gate")
                stack.enter_context(
                    host.register_forward_hook(partial(gate, offset=i - 6))
                )
        yield stats
    n, remaining = divmod(stats["layers"], 12 * depth)
    if (
        not n
        or remaining
        or stats
        != {
            "layers": n * 12 * depth,
            "gates": 48 * n * (depth - 1 + bool(weights[0])),
            "predictions": n * int(bool(weights[0])),
            "native": 12 * n * (depth - 1),
            "q_o": 24 * n * sum(bool(x) for x in weights),
        }
    ):
        raise ValueError(f"Incomplete or unexpected native passes {stats}")
