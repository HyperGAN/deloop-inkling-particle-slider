"""Attribute final-pass Inkling changes to its native attention and MoE messages."""

import argparse
import hashlib
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch
from reasoning_cache import centered
from run_empf import guard, read, runtime
from torch.nn import functional as F

from deloop_inkling.native_inkling import BAND, capture, set_passes, write_json

ROLES = ("q", "k", "v", "mlp")
BRANCHES = {
    "attention": ("q", "k", "v"),
    "moe": ("mlp",),
    "all": ROLES,
}
ATTENTION_BRANCHES = {
    "query": ("q",),
    "key": ("k",),
    "value": ("v",),
    "key_value": ("k", "v"),
    "query_key": ("q", "k"),
    "query_value": ("q", "v"),
    "all": ROLES,
}


def collect_teacher(rt, ids, labels):
    tower = rt.model.model
    messages = {}

    def record(module, args, output):
        messages[BAND[args[2]]] = output

    set_passes(rt.model, 3)
    with tower.message_input.register_forward_hook(record):
        logits = rt.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
    if set(messages) != set(BAND):
        raise ValueError("incomplete final-pass message capture")
    return messages, centered(logits, labels)


def inject(rt, ids, labels, messages, roles):
    def provide(layer, args, kwargs, *, value):
        if len(args) != 2 or "messages" in kwargs:
            raise ValueError("message transplant expects the native first pass")
        return args, {**kwargs, "messages": value}

    def bypass(gate, args, output):
        return args[0]

    set_passes(rt.model, 1)
    with ExitStack() as hooks, capture(rt.model) as (states, counts):
        for layer in BAND:
            block = rt.model.model.layers[layer]
            hooks.enter_context(
                block.register_forward_pre_hook(
                    partial(provide, value=messages[layer]), with_kwargs=True
                )
            )
            for name in set(ROLES) - set(roles):
                gate = getattr(block, name + "_message_gate")
                hooks.enter_context(gate.register_forward_hook(bypass))
        logits = rt.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
    if counts != dict.fromkeys(BAND, 1):
        raise ValueError("message transplant ran extra native decoder layers")
    return centered(logits, labels), torch.stack([states[i][0, -1] for i in BAND])


def measure(live_logits, live_states, target_logits, target_states):
    mse = (live_states.float() - target_states.float()).square().mean(-1)
    return dict(
        mse_by_layer=mse.tolist(),
        mse=mse.mean().item(),
        kl=F.kl_div(
            live_logits.log_softmax(-1),
            target_logits.softmax(-1),
            reduction="batchmean",
        ).item(),
        agree=bool(live_logits.argmax() == target_logits.argmax()),
        option_mse=(live_logits - target_logits).square().mean().item(),
    )


@torch.no_grad()
def run(root, branches, filename):
    rt = runtime()
    cache = root / "data/native-pairs"
    corpus = root / "data/teacher-prompts.json"
    split = read(corpus)
    manifest = read(cache / "complete.json")
    corpus_sha = hashlib.sha256(corpus.read_bytes()).hexdigest()
    if corpus_sha != manifest["corpus_sha256"] or len(split["probe"]) != 32:
        raise ValueError("wrong frozen probe dataset")
    rows = []
    for i, q in enumerate(split["probe"], start=len(split["train"])):
        guard(rt.device)
        cached = torch.load(cache / f"{i:03}.pt", weights_only=True, map_location="cpu")
        if cached["question_id"] != q["id"] or "answerKey" in q:
            raise ValueError("wrong unlabeled probe item")
        ids = rt.tensor(cached["ids"])
        labels = cached["labels"]
        teacher_h = cached["target"][-1].to(rt.device)
        teacher_margin = cached["target_margins"].to(rt.device)
        messages, captured = collect_teacher(rt, ids, labels)
        if not torch.equal(captured, teacher_margin):
            raise ValueError("teacher did not match its frozen decision logits")
        results = {
            "plain": measure(
                cached["neutral_margins"].to(rt.device),
                cached["neutral"][-1].to(rt.device),
                teacher_margin,
                teacher_h,
            ),
        }
        for kind, roles in branches.items():
            logits, states = inject(rt, ids, labels, messages, roles)
            if kind == "all" and (
                not torch.equal(states, teacher_h)
                or not torch.equal(logits, teacher_margin)
            ):
                raise ValueError("all four branches did not exactly reproduce T3")
            results[kind] = measure(logits, states, teacher_margin, teacher_h)
        rows.append(dict(id=q["id"], results=results))
        if len(rows) % 4 == 0:
            print(f"Measured {len(rows)}/32 message interventions", flush=True)
    summary = {
        k: {
            stat: sum(r["results"][k][stat] for r in rows) / len(rows)
            for stat in ("mse", "kl", "agree", "option_mse")
        }
        for k in ("plain", *branches)
    }
    write_json(
        root / filename,
        dict(
            model=rt.identity["files"]["model-00001-of-00001.safetensors"],
            corpus_sha256=corpus_sha,
            teacher_passes=3,
            intervention_passes=1,
            exact_all_messages_control=True,
            count=len(rows),
            branches=branches,
            summary=summary,
            items=rows,
        ),
    )
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split-attention", action="store_true")
    args = parser.parse_args()
    branches = ATTENTION_BRANCHES if args.split_attention else BRANCHES
    name = (
        "attention-roles-oracle.json" if args.split_attention else "message-oracle.json"
    )
    run(args.root, branches, name)
