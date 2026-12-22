"""Intervene on saved errors without training or selecting on the new panel."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import torch
from arc_benchmark import LABELS
from audit_loop_memory import decoder_memories
from compare_joint2_v20 import require
from diagnose_joint2_errors import DEST, MODEL_NAME, table
from empf_shortcut import count_blocks
from joint2_diversity import ROOT as EXPANDED
from probe_joint2_transfer import compare_rotation, eligible, outcome, shift
from reasoning_benchmark import paired
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import ROOTS, case, get_runtime, report
from search_checkpoint_alpha import encoded
from teacher_message_check import split_regions

from deloop_inkling.joint2_slider import MEMORY
from deloop_inkling.native_inkling import BAND, MASTER, set_passes

MODES = (
    "learned",
    "decision",
    "question",
    "options",
    "prefix",
    "basis128",
    "all",
    "history",
    "both",
)
SENTINELS = (0, 95, 96, 191, 192, 438)


def freeze():
    ROOTS[MODEL_NAME] = EXPANDED
    rows, models = table()
    original = read(DEST / "profile.json")
    kept = [i for i, q in enumerate(rows) if eligible(q)]
    require(original["raw"] == digest(case(MODEL_NAME)[1]), "different student")
    frozen_json(
        DEST / "interventions.json",
        {
            "student": MODEL_NAME,
            "master": MASTER,
            "raw": original["raw"],
            "diagnostic_only": True,
            "teacher_passes": 3,
            "student_passes": 1,
            "strength": 1,
            "uses": "Frozen evaluation only. Never use answers or native teacher states from this replay to fit a model.",
            "main": "Compare changing layer 17 at the decision token, before it or everywhere. Preserve trained Q/O and all twelve message gains.",
            "additional": "Change only the stem, the options, the fixed-basis projection of real layer 17, the separate layer 11 history or both true states. Reconstruct native T3 with frozen gates on six controls.",
            "order": "Rotate option text left once. Exclude likely order-dependent items and map the output back to original option identities.",
            "modes": list(MODES),
            "exact_controls": list(SENTINELS),
            "question_ids": [r["id"] for r in rows],
            "shifted_ids": [rows[i]["id"] for i in kept],
            "error_profile": digest(DEST / "profile.json"),
            "sources": {
                p.name: digest(p)
                for p in (
                    Path(__file__),
                    Path(__file__).with_name("probe_joint2_transfer.py"),
                )
            },
            "training_updates": 0,
        },
    )
    return rows, models, kept


def select_memory(predicted, actual, bounds, mode):
    start, options, end = bounds
    require(
        predicted.shape == actual.shape
        and predicted.ndim == 3
        and 0 < start < options < end < predicted.shape[1] - 1,
        "mismatched hidden states",
    )
    if mode in ("learned", "history"):
        return predicted
    if mode in ("all", "both"):
        return actual
    intervals = {
        "question": (start, options),
        "options": (options, end),
        "decision": (predicted.shape[1] - 1, predicted.shape[1]),
        "prefix": (0, predicted.shape[1] - 1),
    }
    require(mode in intervals, "wrong token group")
    i, j = intervals[mode]
    return torch.cat((predicted[:, :i], actual[:, i:j], predicted[:, j:]), 1)


@contextmanager
def replace(slider, pair, bounds, mode):
    history, exit17 = pair
    calls = []

    def apply(module, inputs, output):
        calls.append(1)
        state = slider._memory_pass
        require(
            state is not None
            and state.strength == 1.0
            and state.history.shape == history.shape
            and output.shape == exit17.shape,
            "unexpected native memory dimensions",
        )
        if mode in ("history", "both"):
            state.history = history
        if mode == "basis128":
            basis = module.directions
            require(basis.shape == (2304, 128), "wrong frozen memory basis")
            return (exit17.float() @ basis) @ basis.T
        return select_memory(output, exit17.to(output.dtype), bounds, mode)

    with slider.projections[MEMORY].register_forward_hook(apply):
        yield
    require(len(calls) == 1, "expected one predicted memory")


def final_logits(rt, tokens, letters, depth):
    set_passes(rt.model, depth)
    with count_blocks(rt.model) as counts:
        logits = rt.model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits
    require(
        counts == [depth if i in BAND else 1 for i in range(24)],
        "unexpected number of transformer calls",
    )
    selected = logits[0, -1, letters].float()
    require(selected.shape == (4,) and torch.isfinite(selected).all(), "bad logits")
    return selected


def record(qid, gold, logits):
    return {
        "id": qid,
        "gold": gold,
        "choice": LABELS[logits.argmax().item()],
        "logits": logits.tolist(),
    }


def memory_item(rt, slider, row, encoded_row, models, i):
    qid, gold, tokens, letters = encoded_row
    bounds = split_regions(rt.tokenizer, row, tokens[0].tolist())
    tokens = tokens.to(rt.device)
    messages = []

    def keep(_mod, args):
        if args[2] == 0:
            messages.append(args[:2])

    with rt.model.model.message_input.register_forward_pre_hook(keep):
        ref = final_logits(rt, tokens, letters, 3)
    require(
        len(messages) == 2 and record(qid, gold, ref) == models["t3"][i],
        "native T3 drift",
    )
    actual = messages[-1]
    if i in SENTINELS:
        # This check has no active student. Both native messages should replay exactly.
        replay, _ = decoder_memories(rt, tokens, letters, actual)
        require(
            torch.equal((ref - ref.mean()).reshape(1, -1), replay),
            "teacher message replay changed",
        )
    results = {}
    for mode in MODES:
        with slider.scaled(1.0), replace(slider, actual, bounds, mode):
            logits = final_logits(rt, tokens, letters, 1)
        results[mode] = record(qid, gold, logits)
    require(
        results["learned"] == models[MODEL_NAME][i], "ordinary student logits changed"
    )
    return results


def shift_item(rt, slider, encoded_row):
    qid, gold, tokens, letters = encoded_row
    tokens = tokens.to(rt.device)
    teacher = final_logits(rt, tokens, letters, 3)
    with slider.scaled(1.0):
        student = final_logits(rt, tokens, letters, 1)
    return {"t3": record(qid, gold, teacher), MODEL_NAME: record(qid, gold, student)}


def summarize_memory(rows, models, packets):
    results = {key: outcome([r[key] for r in packets]) for key in MODES}
    results["t3"] = outcome(models["t3"])
    scores = report(rows, results)
    targets = set(read(DEST / "profile.json")["teacher_only_ids"])
    require(len(targets) == 90, "unexpected student error set")
    for label, rec in scores.items():
        subset = results[label]["items"]
        rec["recovered_of_90"] = sum(
            x["gold"] == x["choice"] for x in subset if x["id"] in targets
        )
        rec["recovered_ids"] = [
            x["id"] for x in subset if x["id"] in targets and x["gold"] == x["choice"]
        ]
    frozen_json(DEST / "memory-results.json", scores)
    print(
        "Verified memory replays",
        [
            (
                k,
                v["correct"],
                v["recovered_of_90"],
                v["paired"].get("learned", {}).get("lost", 0),
            )
            for k, v in scores.items()
        ],
        flush=True,
    )


def summarize_shift(rows, models, packets, kept):
    original = {k: outcome([models[k][i] for i in kept]) for k in ("t3", MODEL_NAME)}
    moved = {k: outcome([r[k] for r in packets]) for k in original}
    score = report([shift(rows[i]) for i in kept], moved)
    saved = {}
    targets = set(read(DEST / "profile.json")["teacher_only_ids"])
    for name, before in original.items():
        col = compare_rotation(before, moved[name])
        col["by_old_gold"] = {}
        for gold in LABELS:
            slots = [
                j for j, item in enumerate(before["items"]) if item["gold"] == gold
            ]
            col["by_old_gold"][gold] = compare_rotation(
                *[
                    outcome([batch[name]["items"][j] for j in slots])
                    for batch in (original, moved)
                ]
            )
        old = before["items"]
        new = moved[name]["items"]
        mask = [j for j, x in enumerate(old) if x["id"] in targets]
        col["remaining_errors"] = {
            "population": len(mask),
            "now_correct": sum(new[j]["choice"] == new[j]["gold"] for j in mask),
            "same_letter": sum(new[j]["choice"] == old[j]["choice"] for j in mask),
            "same_answer_text": sum(
                LABELS[(LABELS.index(new[j]["choice"]) + 1) % 4] == old[j]["choice"]
                for j in mask
            ),
        }
        saved[name] = col
    saved["shifted_scores"] = score
    saved["teacher_vs_student_after_shift"] = paired(moved["t3"], moved[MODEL_NAME])
    frozen_json(DEST / "shift-results.json", saved)
    for k in original:
        print(
            "Verified option rotation",
            k,
            {x: v for x, v in saved[k].items() if x != "by_old_gold"},
            flush=True,
        )


@torch.no_grad()
def run(kind):
    rows, models, kept = freeze()
    if kind == "freeze":
        print("Verified error panels", len(rows), len(kept), flush=True)
        return
    indices = list(range(len(rows))) if kind == "memory" else kept
    parts = DEST / kind
    parts.mkdir(exist_ok=True)
    rt = get_runtime()
    batch = encoded(
        rt, [rows[i] if kind == "memory" else shift(rows[i]) for i in indices]
    )
    _, raw, _, _, _, _, load = case(MODEL_NAME)
    slider, meta = load(raw, rt.model.model)
    packets = []
    try:
        require(meta["steps"] == 896 and meta["ema_decay"] is None, "wrong student")
        for j, i in enumerate(indices):
            path = parts / f"{i:03}.json"
            if not path.exists():
                guard(rt.device)
                rec = (
                    memory_item(rt, slider, rows[i], batch[j], models, i)
                    if kind == "memory"
                    else shift_item(rt, slider, batch[j])
                )
                frozen_json(path, rec)
            rec = read(path)
            require(
                set(rec) == set(MODES if kind == "memory" else ("t3", MODEL_NAME))
                and all((x["id"], x["gold"]) == batch[j][:2] for x in rec.values()),
                "changed replay items",
            )
            packets.append(rec)
            if j + 1 in {round(len(indices) * k / 4) for k in range(1, 5)}:
                print("Verified", kind, j + 1, "of", len(indices), flush=True)
    finally:
        slider.close()
    if kind == "memory":
        summarize_memory(rows, models, packets)
    else:
        summarize_shift(rows, models, packets, kept)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("freeze", "memory", "shift"))
    args = parser.parse_args()
    run(args.kind)
