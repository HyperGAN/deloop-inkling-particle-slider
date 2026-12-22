"""Standalone inference for the two Inkling Unbound v3 Joint2 RAW sliders.

Run from a downloaded model repository. No training packages, remote Python
imports or teacher cache are required. See THIRD_PARTY_NOTICES.txt.
"""

import argparse
import hashlib
import json
import os
import re
from contextlib import ExitStack, contextmanager
from functools import partial
from math import sqrt
from pathlib import Path

# Match the teacher capture's native PyTorch convolution.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from huggingface_hub import snapshot_download
from packed import PackedExperts
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn import functional as F
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopTextConfig,
)

ROOT = Path(__file__).absolute().parent
SPEC = json.loads((ROOT / "joint2.json").read_text())
SHARD = "model-00001-of-00001.safetensors"
EXPERT_PREFIX = re.compile(r"model\.llm\.layers\.\d+\.mlp\.experts\.")
BAND = range(6, 18)
LETTERS = "ABCD"
MEMORY = "projections.loop_exit_memory"


def checked(path, expected):
    path = Path(path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(
                f"Checksum mismatch in {path.name}. Use the pinned files in joint2.json."
            )
    return path


class PackedText(Inkling2LoopForCausalLM):
    @classmethod
    def is_custom_code(cls):
        # Use the Transformers text tower's built-in weight conversion once.
        return False

    def __init__(self, config):
        super().__init__(config)
        for layer in self.model.layers:
            layer.mlp.experts = PackedExperts(layer.mlp.experts)


def load_base(base=None, device="cuda:0"):
    """Load only the text tower and verify all seven inputs, including the 19.5 GB shard."""
    device = torch.device(device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        raise ValueError("Select an available CUDA device such as cuda:0")
    torch.cuda.set_device(device)
    files = SPEC["base_sha256"]
    if base is None:
        base = snapshot_download(
            SPEC["base"],
            revision=SPEC["revision"],
            allow_patterns=list(files),
            token=False,
        )
    base = Path(base)
    for name, digest in files.items():
        checked(base / name, digest)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    config = Inkling2LoopTextConfig.from_dict(
        json.loads((base / "config.json").read_text())["text_config"]
    )
    if (
        config.num_hidden_layers,
        config.hidden_size,
        config.loop_num_passes,
        config.loop_layer_index_start,
        config.loop_layer_index_end,
    ) != (24, 2304, 3, 6, 18):
        raise ValueError(
            "This adapter requires Inkling Unbound v3 with native loop [6,18)"
        )
    generation = json.loads((base / "generation_config.json").read_text())
    config.pad_token_id = generation["pad_token_id"]
    config.eos_token_id = generation["eos_token_id"]
    with safe_open(base / SHARD, framework="pt", device="cpu") as shard:
        dense = {
            k: shard.get_tensor(k)
            for k in shard.keys()  # noqa: SIM118 - safe_open exposes keys(), not a dict
            if k.startswith("model.llm.") and not EXPERT_PREFIX.match(k)
        }
        model, report = PackedText.from_pretrained(
            None,
            config=config,
            state_dict=dense,
            dtype=torch.bfloat16,
            device_map={"": str(device)},
            attn_implementation="eager",
            output_loading_info=True,
        )
        for field in (
            "missing_keys",
            "unexpected_keys",
            "mismatched_keys",
            "error_msgs",
        ):
            if report.get(field):
                raise ValueError(
                    f"Failed strict text weight load ({field}): {report[field]}"
                )
        del dense
        for index, layer in enumerate(model.model.layers):
            layer.mlp.experts.load_packed(
                shard, f"model.llm.layers.{index}.mlp.experts", device, resident=True
            )
    if any(t.device != device for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Expected a fully GPU-resident text model")
    return model.eval().requires_grad_(False), tokenizer


def read_adapter(label, device):
    item = SPEC["adapters"][str(label)]
    path = checked(ROOT / item["filename"], item["sha256"])
    state = load_file(path, device=str(device))
    if (
        len(state) != 261
        or sum(x.numel() for x in state.values()) != 2731264
        or any(x.dtype != torch.float32 for x in state.values())
    ):
        raise ValueError("Invalid Joint2 state")
    return state


def _mlp(s, name, x):
    for i in (0, 2, 4, 6):
        key = f"{name}.{i}"
        x = F.linear(x, s[key + ".weight"], s[key + ".bias"])
        if i != 6:
            x = F.leaky_relu(x, 0.2)
    return x


def _branch(s, name, x, strength):
    # SharedNetBranch from Particle Sliders Core 0.19.0, evaluated on stored FP32 tensors.
    h = F.linear(x.float(), s[name + ".down.weight"])
    q = _mlp(s, name + ".router", h)
    particles = s["particles"]
    w = (q @ particles.T / sqrt(particles.shape[1])).softmax(-1)
    mixed = _mlp(s, "net.net", torch.cat((h, w @ particles), dim=-1))
    return F.linear(mixed, s[name + ".up.weight"]) * (8.0 / 16.0) * strength


def _predict_memory(s, x, strength):
    h = x.float()
    basis = s[MEMORY + ".directions"]
    coords, discard = _branch(s, MEMORY, h, strength).split((128, 1), dim=-1)
    outside = h - (h @ basis) @ basis.T
    scale = (h.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    correction = (coords @ basis.T) * (scale * sqrt(h.shape[-1]))
    return (h + correction - discard.tanh() * outside).to(x.dtype)


@contextmanager
def configured(model, adapter="1792", strength=0.5, passes=1):
    """Set native depth and attach temporary hooks. Use one context per model at a time."""
    tower = model.model
    if (
        passes not in (1, 2, 3)
        or not 0 <= strength <= 1.5
        or (strength and passes != 1)
    ):
        raise ValueError(
            "Use strength in [0, 1.5] on one pass. Native controls require strength zero."
        )
    if getattr(tower, "_joint2_active", False):
        raise RuntimeError("An adapter context is already active")
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected a frozen model in evaluation mode")
    if strength:
        state = read_adapter(adapter, next(tower.parameters()).device)
        gains = state[MEMORY + ".message_gains"].tanh() * strength
    pair = None

    def residual(module, args, output, *, name):
        delta = _branch(state, name, args[0], strength)
        return output + delta.to(output.dtype)

    def receive(layer, args, kwargs, *, index):
        nonlocal pair
        if len(args) != 2 or kwargs.get("messages") is not None:
            raise ValueError("Requires the native one-pass loop boundary")
        if index == 6:
            hidden, blocks = args
            if blocks.shape[-2] != 1:
                raise ValueError("Expected a single pre-loop history slot")
            # Use the pre-loop hidden state for history and predict the layer-17 memory
            # at every token. No teacher activations are available at inference.
            prior = hidden.unsqueeze(-2)
            history = torch.cat((blocks, prior, prior), dim=-2)[..., -1:, :]
            pair = (history, _predict_memory(state, hidden, strength))
        messages = tower.message_input(*pair, index - 6)
        return args, {**kwargs, "messages": messages}

    def blend(gate, args, output, *, index):
        return torch.lerp(args[0].float(), output.float(), gains[index - 6]).to(
            args[0].dtype
        )

    previous = tower.config.loop_num_passes
    tower._joint2_active = True
    try:
        tower.config.loop_num_passes = passes
        with ExitStack() as stack:
            if strength:
                for i in BAND:
                    layer = tower.layers[i]
                    for kind in ("q_proj", "o_proj"):
                        linear = getattr(layer.self_attn, kind).linear
                        name = f"projections.layer_{i}_{kind}"
                        stack.enter_context(
                            linear.register_forward_hook(partial(residual, name=name))
                        )
                    stack.enter_context(
                        layer.register_forward_pre_hook(
                            partial(receive, index=i), with_kwargs=True
                        )
                    )
                    for role in ("q", "k", "v", "mlp"):
                        gate = getattr(layer, role + "_message_gate")
                        stack.enter_context(
                            gate.register_forward_hook(partial(blend, index=i))
                        )
            yield
    finally:
        pair = None
        tower.config.loop_num_passes = previous
        del tower._joint2_active


def render(tokenizer, user):
    result = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        reasoning_effort="none",
        add_generation_prompt=True,
        tokenize=False,
    )
    return result + "<|message_model|><|content_text|>"


def encode_question(tokenizer, question, options):
    lines = [f"{k}. {answer}" for k, answer in zip(LETTERS, options, strict=True)]
    user = (
        "Choose the correct answer. Reply with one letter (A, B, C, or D).\n\n"
        + question
        + "\n"
        + "\n".join(lines)
    )
    prompt = render(tokenizer, user) + "Answer:"
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    letters = []
    for letter in LETTERS:
        candidate = tokenizer.encode(prompt + " " + letter, add_special_tokens=False)
        if candidate[:-1] != ids:
            raise ValueError("Each answer must be a one-token extension")
        letters.append(candidate[-1])
    return ids, letters


@torch.no_grad()
def last_logits(model, ids):
    tokens = torch.tensor(
        [ids], dtype=torch.long, device=next(model.parameters()).device
    )
    return (
        model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    )


def answer(model, tokenizer, question, options):
    ids, letters = encode_question(tokenizer, question, options)
    scores = last_logits(model, ids)[letters]
    return LETTERS[scores.argmax().item()], scores.tolist()


def complete(model, tokenizer, prompt, limit):
    """Greedy full-prefix illustration. No KV-cache assumptions."""
    ids = tokenizer.encode(render(tokenizer, prompt), add_special_tokens=False)
    start = len(ids)
    for _ in range(limit):
        token = last_logits(model, ids).argmax().item()
        if token == model.config.eos_token_id:
            break
        ids.append(token)
    return tokenizer.decode(ids[start:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        type=Path,
        help="Existing Unbound v3 folder. Omit to download the pinned revision.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--adapter", choices=tuple(SPEC["adapters"]), default="1792")
    parser.add_argument(
        "--strength",
        type=float,
        help="Defaults to 0.5 for the slider and 0 for native controls.",
    )
    parser.add_argument("--passes", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument(
        "--question", help="A four-choice question. Requires --options."
    )
    parser.add_argument("--options", nargs=4, metavar=("A", "B", "C", "D"))
    parser.add_argument(
        "--prompt",
        help="Try a short greedy completion instead of a four-choice question.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()
    if (args.question is None) != (args.options is None) or (
        args.prompt is not None and args.question is not None
    ):
        parser.error("Use --question and --options together, or --prompt alone")
    strength = (
        (0.5 if args.passes == 1 else 0.0) if args.strength is None else args.strength
    )
    if not 0 <= strength <= 1.5 or (args.passes != 1 and strength):
        parser.error("Only one pass accepts a slider strength above zero, up to 1.5")
    if not 1 <= args.max_new_tokens <= 128:
        parser.error("--max-new-tokens must be between 1 and 128")
    model, tokenizer = load_base(args.base, args.device)
    with configured(model, args.adapter, strength, args.passes):
        if args.prompt is not None:
            print(complete(model, tokenizer, args.prompt, args.max_new_tokens))
        else:
            question = (
                args.question
                or "Which instrument should you use to measure water temperature?"
            )
            options = args.options or [
                "A ruler",
                "A thermometer",
                "A balance",
                "A clock",
            ]
            choice, scores = answer(model, tokenizer, question, options)
            print(f"{choice}. {options[LETTERS.index(choice)]}")
            print("A–D logits", scores)


if __name__ == "__main__":
    main()
