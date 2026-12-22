"""Keep all three native passes and vary where the previous pass is received."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from arc_benchmark import encode
from compare_joint2_v20 import require
from run_anima_joint2 import Runtime
from run_empf import guard, read, runtime
from run_joint2_rotation import ROOT
from run_reasoning_screen import digest, frozen_json
from score_joint2_long import BareModel, historical_panels
from score_joint2_releases import metrics
from search_checkpoint_alpha import encoded, score
from transformers.models.inkling2_loop import modeling_inkling2_loop

from deloop_inkling.native_inkling import BAND, MASTER

NATIVE = "c6e4d1c3a5705455679d161750ec77eee3dc54cf04766a3eb4c17bc2066d32f9"
GATES = ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")
MODES = ("bypass", "decision_only", "prefix_only")


def select_tokens(mode, ungated, gated):
    """Bypass the *whole* gate at excluded positions, including its forget term."""
    require(
        (mode in MODES or isinstance(mode, tuple))
        and ungated.shape == gated.shape
        and gated.ndim == 3
        and gated.shape[1] >= 2,
        "unexpected gate intervention",
    )
    source = ungated.to(gated.dtype)
    if isinstance(mode, tuple):
        start, end = mode
        require(0 <= start < end <= source.shape[1], "invalid token interval")
        return torch.cat(
            (source[:, :start], gated[:, start:end], source[:, end:]), dim=1
        )
    if mode == "bypass":
        return source
    if mode == "decision_only":
        return torch.cat((source[:, :-1], gated[:, -1:]), dim=1)
    return torch.cat((gated[:, :-1], source[:, -1:]), dim=1)


@contextmanager
def at_receivers(tower, mode):
    """Existing gates run on passes two and three only. Leave pass one untouched."""
    layers, gates = Counter(), Counter()

    def count(layer, args, result):
        layers[layer] += 1

    def route(gate, args, result):
        gates[gate] += 1
        return select_tokens(mode, args[0], result)

    with ExitStack() as stack:
        for i, layer in enumerate(tower.layers):
            stack.enter_context(layer.register_forward_hook(count))
            if i in BAND:
                for attr in GATES:
                    stack.enter_context(
                        getattr(layer, attr).register_forward_hook(route)
                    )
        yield layers, gates


def run_panel(rt, mode, rows, *, ranges=None):
    items = []
    for i, row in enumerate(rows):
        if i % 8 == 0:
            guard(rt.device)
        with at_receivers(rt.model.model, mode if ranges is None else ranges[i]) as (
            layers,
            gates,
        ):
            one = score(rt, BareModel(), 0.0, [row], 3)
        require(
            len(layers) == 24
            and all(
                layers[layer] == (3 if j in BAND else 1)
                for j, layer in enumerate(rt.model.model.layers)
            )
            and len(gates) == 48
            and set(gates.values()) == {2},
            "wrong layer or gate count",
        )
        items.extend(one["items"])
    return {
        "items": items,
        "total": len(items),
        "correct": sum(a["choice"] == a["gold"] for a in items),
    }


@torch.no_grad()
def run():
    require(
        digest(Path(modeling_inkling2_loop.__file__)) == NATIVE,
        "unexpected native model implementation",
    )
    dest = ROOT / "teacher-messages"
    dest.mkdir(exist_ok=True)
    panels = historical_panels()
    settings = {
        "role": "teacher mechanism only, no adapter or optimizer updates",
        "master": MASTER,
        "source": NATIVE,
        "panels": {k: v[1] for k, v in panels.items()},
        "all_modes_native_passes": 3,
        "modes": list(MODES),
        "intervention": "where disabled, replace the entire gate result with its input for Q, K, V, MLP on both later passes",
        "decision": "last prompt token before next-token prediction",
    }
    frozen_json(dest / "plan.json", settings)
    require(
        read(ROOT / "arc/protocol.json")["panels"] == settings["panels"],
        "held-out panels changed",
    )
    rt = runtime(runtime_class=Runtime)
    require(
        not any(p.requires_grad for p in rt.model.parameters()), "expected frozen model"
    )
    inputs = {}
    for key, (rows, sha) in panels.items():
        data = encoded(rt, rows)
        for row, (_, _, ids, labels) in zip(rows, data, strict=True):
            prompt_tokens, letters = encode(
                rt.tokenizer, {k: v for k, v in row.items() if k != "answerKey"}
            )
            require(
                torch.equal(prompt_tokens, ids) and labels == letters,
                "answer key altered model inputs",
            )
        inputs[key] = (data, sha)
    results = {
        name: {k: read(ROOT / f"arc/{name}-{k}.json")["outcome"] for k in panels}
        for name in ("t1", "t2", "t3")
    }
    for mode in MODES:
        results[mode] = {}
        for key, (rows, sha) in inputs.items():
            path = dest / f"{mode}-{key}.json"
            config = {"mode": mode, "panel": sha, "plan": digest(dest / "plan.json")}
            if not path.exists():
                result = run_panel(rt, mode, rows)
                frozen_json(path, {"config": config, "outcome": result})
            packet = read(path)
            require(packet["config"] == config, "different intervention")
            results[mode][key] = packet["outcome"]
            print(mode, key, packet["outcome"]["correct"], "/", len(rows), flush=True)
    report = metrics(results, inputs)
    for depth in (1, 2, 3):
        # Recheck native estimates after removing all hooks.
        for key, (data, _) in inputs.items():
            guard(rt.device)
            sample = score(rt, BareModel(), 0.0, [data[0], data[-1]], depth)
            ref = results[f"t{depth}"][key]["items"]
            require(
                sample["items"] == [ref[0], ref[-1]],
                "unmodified control differs after intervention",
            )
    pairs = [
        (x, y)
        for k in panels
        for x, y in zip(
            results["bypass"][k]["items"], results["t1"][k]["items"], strict=True
        )
    ]
    frozen_json(
        dest / "scores.json",
        {
            "table": report,
            "key_free_encoding": len(pairs),
            "no_gate_equals_t1_all_four_logits": sum(
                x["logits"] == y["logits"] for x, y in pairs
            ),
            "post_hook_native_replays": 12,
            "passes": 3,
            "layer_calls_per_question": 48,
            "gate_calls_per_question": 96,
        },
    )
    print("exact bypass", sum(x == y for x, y in pairs), "/", len(pairs), flush=True)


def split_regions(tokenizer, row, ids):
    """Find receiver spans in token coordinates without looking at the answer key."""
    choices = "\n".join(
        f"{k}. {v}" for k, v in zip("ABCD", row["choices"]["text"], strict=True)
    )
    body = row["question"] + "\n" + choices
    text = tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    require(text.count(body) == 1, "ambiguous question span")
    start = text.index(body)
    prompt = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    require(prompt["input_ids"] == ids, "template did not round trip")
    offsets = prompt["offset_mapping"]
    start_choices = start + len(body) - len(choices)
    end = start + len(body)
    bounds = [sum(j <= pos for _, j in offsets) for pos in (start, start_choices, end)]
    a, b, c = bounds
    require(
        0 < a < b < c < len(ids) - 1
        and offsets[a][0] == start
        and offsets[b][0] == start_choices
        and offsets[c][0] == end,
        "a token crosses a region boundary",
    )
    return (a, b, c)


def region_masks(bounds, n):
    a, b, c = bounds
    return {
        "question": (a, b),
        "options": (b, c),
        "content": (a, c),
        "trailer": (c, n),
        "prefix_only": (0, n - 1),
        "decision_only": (n - 1, n),
    }


def region_plan(tokenizer):
    """Separate question content from both constant parts of the chat template."""
    from run_anima_joint2 import SOURCE

    path = ROOT / "transfer/validation.json"
    require(
        digest(path) == read(ROOT / "transfer/plan.json")["validation_panel_sha256"],
        "additional questions changed",
    )
    panels = {**historical_panels(), "validation": (read(path), digest(path))}
    corpus = SOURCE / "data/teacher-prompts.json"
    require(
        digest(corpus) == read(ROOT / "plan.json")["corpus_sha256"],
        "training pool changed",
    )
    train = read(corpus)["train"]
    tables = read(ROOT / "positions.json")["tables"]
    by_id = {}
    heads, tails = set(), set()
    coverage = {"fixed": Counter(), "rotated": Counter()}
    for i, q in enumerate(train + [q for rows, _ in panels.values() for q in rows]):
        ids = encode(tokenizer, {k: v for k, v in q.items() if k != "answerKey"})[0][
            0
        ].tolist()
        spans = split_regions(tokenizer, q, ids)
        a, b, c = spans
        heads.add(tuple(ids[:a]))
        tails.add(tuple(ids[c:]))
        by_id[q["id"]] = [a, b, c, len(ids)]
        if i < len(train):
            for name, last in (("fixed", 1), ("rotated", 4)):
                positions = {
                    p for xs in tables[i][:last] for p in xs[:2] if p != len(ids) - 1
                }
                for p in positions:
                    coverage[name][
                        "header"
                        if p < a
                        else "question"
                        if p < b
                        else "options"
                        if p < c
                        else "trailer"
                    ] += 1
    require(
        len(by_id) == 887
        and len(heads) == len(tails) == 1
        and sum(coverage["fixed"].values()) == 888
        and sum(coverage["rotated"].values()) == 3576,
        "prompt template or exposure mismatch",
    )
    dest = ROOT / "teacher-messages/regions"
    dest.mkdir(exist_ok=True)
    plan = {
        "diagnostic": "post hoc text region check with frozen native T3 only",
        "teacher_protocol": digest(dest.parent / "plan.json"),
        "source": NATIVE,
        "datasets": {k: v[1] for k, v in panels.items()},
        "training_pool": digest(corpus),
        "optimizer_steps": 0,
        "header": list(next(iter(heads))),
        "trailer": list(next(iter(tails))),
        "distinct_preanswer_positions": {k: dict(v) for k, v in coverage.items()},
        "regions": ["content", "trailer", "question", "options"],
        "extra_validation_masks": ["prefix_only", "decision_only"],
        "indices": "[first question, first choice, first trailer, prompt length]",
        "bounds": by_id,
    }
    frozen_json(dest / "plan.json", plan)
    return dest, panels, plan


@torch.no_grad()
def regions():
    from reasoning_benchmark import paired
    from score_joint2_releases import log_probs

    require(
        digest(Path(modeling_inkling2_loop.__file__)) == NATIVE,
        "native revision differs",
    )
    rt = runtime(runtime_class=Runtime)
    dest, panels, plan = region_plan(rt.tokenizer)
    report = {}
    for key, (rows, sha) in panels.items():
        validation = key == "validation"
        archive = ROOT / ("transfer" if validation else "arc")
        reference = read(archive / f"t3-{key}.json")["outcome"]
        inputs = encoded(rt, rows)
        modes = plan["regions"] + (plan["extra_validation_masks"] if validation else [])
        for mode in modes:
            masks = []
            for ident, _, tokens, _ in inputs:
                a, b, c, n = plan["bounds"][ident]
                require(n == tokens.shape[1], "changed prompt length")
                masks.append(region_masks((a, b, c), n)[mode])
            cfg = {"mode": mode, "panel": sha, "plan": digest(dest / "plan.json")}
            path = dest / f"{mode}-{key}.json"
            if not path.exists():
                result = run_panel(rt, mode, inputs, ranges=masks)
                frozen_json(path, {"config": cfg, "outcome": result})
            record = read(path)
            require(record["config"] == cfg, "changed region")
            result = record["outcome"]
            cases = result["items"]
            require(
                len(cases) == len(inputs) == result["total"]
                and result["correct"] == sum(x["gold"] == x["choice"] for x in cases)
                and all(len(log_probs(x)) == 4 for x in cases),
                "invalid regional results",
            )
            summary = {
                "correct": result["correct"],
                "n": len(cases),
                "teacher_choices": sum(
                    x["choice"] == y["choice"]
                    for x, y in zip(cases, reference["items"], strict=True)
                ),
                "vs_teacher": paired(result, reference),
            }
            report.setdefault(key, {})[mode] = summary
            print(
                key,
                mode,
                summary["correct"],
                "/",
                len(cases),
                "match",
                summary["teacher_choices"],
                flush=True,
            )
        control = score(rt, BareModel(), 0.0, [inputs[0], inputs[-1]], 3)
        require(
            control["items"] == [reference["items"][0], reference["items"][-1]],
            "teacher after interventions differs",
        )
    frozen_json(dest / "scores.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        nargs="?",
        choices=["standard", "prepare", "regions"],
        default="standard",
    )
    action = parser.parse_args().action
    if action == "standard":
        run()
    elif action == "regions":
        regions()
    else:
        from run_empf import MODEL
        from transformers import AutoTokenizer

        _, _, plan = region_plan(
            AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        )
        print(
            len(plan["bounds"]),
            len(plan["header"]),
            len(plan["trailer"]),
            plan["distinct_preanswer_positions"],
        )
