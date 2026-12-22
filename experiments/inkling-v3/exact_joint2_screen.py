"""Reuse the frozen prefix for serial ARC, checking logits against archived full forwards."""

import argparse
import fcntl
from functools import partial
from pathlib import Path
from time import perf_counter

import probe_joint2_errors as errors
import probe_joint2_history as causal
import recheck_joint2_arc as previous
import resident_joint2_prefix as prefix
import strict_joint2_gate as gate
import torch
from cache_joint2_history import ROOT as HISTORY
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from diagnose_joint2_errors import MODEL_NAME, table
from fast_joint2_metrics import DEST
from probe_joint2_transfer import outcome
from reasoning_benchmark import paired
from report_joint2_content import ARM, ROOTS
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import ROOTS as BINDINGS
from score_joint2_content import case, loader, report
from search_checkpoint_alpha import score
from value_path_benchmark import verify

FOLDER = DEST / "serial"
CACHE = FOLDER / "prefix"
NAMES = ("data896", "rotated", "content", "wide", "mixed")
CHECKS = errors.SENTINELS


def plan(rows):
    FOLDER.mkdir(parents=True, exist_ok=True)
    BINDINGS.update(ROOTS)
    BINDINGS["history"] = HISTORY
    frozen_json(
        FOLDER / "design.json",
        {
            "ids": [q["id"] for q in rows],
            "checks": list(CHECKS),
            "models": list(NAMES),
            "raw112": {
                k: digest(verified_raw(ROOTS[k] / ARM, 112)) for k in (*NAMES, "fixed")
            },
            "native_passes": 1,
            "strength": 1.0,
            "rank": "Correct answers at unit strength. Do not select on interim metrics.",
            "policy": "Serial per prompt. Frozen layers 0 to 5 are computed once. Compare all four logits with archived T1, T2, T3 and the latest student on six controls before using the cache.",
            "rule": "Compare the 112-step history model to the matched 112-step data896 control on 439 previously used questions. Require strictly more correct answers for continuation.",
            "source": {
                p.name: digest(p)
                for p in (
                    Path(__file__),
                    Path(prefix.__file__),
                    Path(errors.__file__),
                    Path(causal.__file__),
                    Path(gate.__file__),
                )
            },
            "curve": "Measure the effect of training for longer on data896 using existing RAWs at 112, 448 and 896. No checkpoint reselection.",
            "optimizer_updates": 0,
        },
    )


def validate(rt, inputs, models):
    _, raw, *_, load = case(MODEL_NAME)
    slider, _ = load(raw, rt.model.model)
    try:
        block = [inputs[i] for i in CHECKS]
        for depth, name in ((1, "t1"), (2, "t2"), (3, "t3"), (1, MODEL_NAME)):
            guard(rt.device)
            state = score(rt, slider, float(name == MODEL_NAME), block, depth)
            require(
                state["items"] == [models[name][i] for i in CHECKS],
                f"prefix changed {name} logits",
            )
    finally:
        slider.close()
    frozen_json(
        FOLDER / "verified.json",
        {
            "controls": list(CHECKS),
            "raw": digest(raw),
            "prefix": digest(CACHE / "manifest.json"),
            "models": ["t1", "t2", "t3", MODEL_NAME],
            "logits_exact": 4 * 4 * len(CHECKS),
        },
    )
    print("Verified serial native and RAW controls", flush=True)


def panels(inputs):
    sha = digest(FOLDER / "design.json")
    return {
        f"part-{j:03d}": (inputs[j : j + 48], sha) for j in range(0, len(inputs), 48)
    }


def early(rt, inputs, name, tick=112):
    require(
        tick == 112 or (tick == 448 and name == "data896"), "unregistered diagnostic"
    )
    dest = FOLDER / str(tick)
    dest.mkdir(exist_ok=True)
    root = BINDINGS[name]
    raw = verified_raw(root / ARM, tick)
    spec = (name, raw, tick, 1.0, 1, 1, loader(name))
    start = perf_counter()
    records = verify(rt, spec, panels(inputs), dest)
    result = outcome([q for entry in records.values() for q in entry["items"]])
    require(result["total"] == 439, "incomplete screen")
    frozen_json(dest / f"{name}.json", {"outcome": result, "raw": digest(raw)})
    print(
        "Verified serial",
        tick,
        name,
        result["correct"],
        "correct",
        round(perf_counter() - start, 1),
        "s this session",
        flush=True,
    )
    return result


def qualify_history(rt, inputs, models, *, finish):
    a = early(rt, inputs, "data896")
    raw = verified_raw(HISTORY / ARM, 112)
    spec = ("history", raw, 112, 1.0, 1, 1, loader("history"))
    proof, b = gate.evaluate(
        rt, inputs, spec, a, models["t2"], FOLDER / "112", finish=finish
    )
    print("Verified strict comparison", proof, flush=True)
    if b is None:
        require(
            not proof["strict_win"] and proof["upper"] <= a["correct"],
            "unresolved screen",
        )
        frozen_json(HISTORY / "proof/eliminated.json", proof)
        return
    frozen_json(FOLDER / "112/history.json", {"outcome": b, "raw": digest(raw)})
    data = {"data896": a, "history": b}
    receipt = read(HISTORY / "proof/screen.json")
    raw = read(FOLDER / "112/history.json")["raw"]
    require(receipt["raw_sha256"] == raw, "wrong screen")
    result = {
        "counts": {k: v["correct"] for k, v in data.items()},
        "promoted": b["correct"] > a["correct"],
        "raw_sha256": raw,
        "control_raw_sha256": read(FOLDER / "112/data896.json")["raw"],
        "pairs": paired(b, a),
        "total": 439,
        "step": 112,
        "serial": True,
        "plan": digest(FOLDER / "design.json"),
    }
    frozen_json(HISTORY / "proof/decision.json", result)
    print("Verified history decision", result, flush=True)


def previous_arms(rt, inputs):
    first = {name: early(rt, inputs, name)["correct"] for name in NAMES}
    states = [
        torch.load(
            verified_raw(ROOTS[k] / ARM, 112),
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )["slider"]
        for k in ("fixed", "rotated")
    ]
    require(
        states[0].keys() == states[1].keys()
        and all(torch.equal(v, states[1][k]) for k, v in states[0].items()),
        "control diverged before rotation began",
    )
    first["fixed"] = first["rotated"]
    last = {k: previous.original(k)["correct"] for k in first}
    result = {
        "early": first,
        "latest": last,
        "order": previous.selection_stability(first, last),
        "shared_fixed_rotation_state": len(states[0]),
    }
    frozen_json(FOLDER / "ranking.json", result)
    print("Verified serial ranking", result, flush=True)


def feedback(rt, inputs, rows, models):
    causal.freeze()
    causal.controls(rt, inputs, models)
    base = {k: outcome(models[k]) for k in ("t1", "t2", "t3", MODEL_NAME)}
    missed = set(read(errors.DEST / "profile.json")["teacher_only_ids"])
    blocks = {
        f"panel-{j}": (inputs[j : j + 96], digest(causal.FOLDER / "plan.json"))
        for j in range(0, len(rows), 96)
    }
    for mode in causal.BRANCHES:
        guard(rt.device)
        key = (mode, *case(MODEL_NAME)[1:])
        answers = verify(
            rt,
            key,
            blocks,
            causal.FOLDER,
            gain_scope=(
                partial(causal.refresh, mode=mode),
                {"mode": mode, "plan": read(causal.FOLDER / "plan.json")["source"]},
            ),
        )
        value = outcome([r for entry in answers.values() for r in entry["items"]])
        recovered = sum(
            r["id"] in missed and r["choice"] == r["gold"] for r in value["items"]
        )
        base[mode] = value
        print(
            "Verified one-pass feedback",
            mode,
            value["correct"],
            "correct",
            paired(value, base[MODEL_NAME]),
            recovered,
            "of 90",
            flush=True,
        )
    frozen_json(causal.FOLDER / "scores.json", report(rows, base))


def intervention(rt, inputs, rows, models):
    errors.freeze()
    parts = errors.DEST / "memory"
    _, raw, *_, load = case(MODEL_NAME)
    slider, meta = load(raw, rt.model.model)
    packets = []
    try:
        require(meta["steps"] == 896 and meta["ema_decay"] is None, "wrong student")
        for i, (row, batch) in enumerate(zip(rows, inputs, strict=True)):
            path = parts / f"{i:03}.json"
            if not path.exists():
                guard(rt.device)
                frozen_json(path, errors.memory_item(rt, slider, row, batch, models, i))
            value = read(path)
            require(
                set(value) == set(errors.MODES)
                and all((v["id"], v["gold"]) == batch[:2] for v in value.values())
                and value["learned"] == models[MODEL_NAME][i],
                "damaged intervention",
            )
            packets.append(value)
            if i + 1 in (110, 220, 329, 439):
                print("Verified intervention", i + 1, flush=True)
    finally:
        slider.close()
    errors.summarize_memory(rows, models, packets)


@torch.no_grad()
def main(tasks):
    rows, models = table()
    plan(rows)
    rt, inputs = prefix.open_panel(rows, CACHE, only_prefix=tasks == ["prefix"])
    if rt is None:
        return
    validate(rt, inputs, models)
    for action in tasks:
        guard(rt.device)
        if action == "live":
            feedback(rt, inputs, rows, models)
        elif action == "memory":
            intervention(rt, inputs, rows, models)
        elif action in ("history", "gate"):
            qualify_history(rt, inputs, models, finish=action == "history")
        elif action == "previous":
            previous_arms(rt, inputs)
        elif action == "curve":
            values = {
                "112": early(rt, inputs, "data896"),
                "448": early(rt, inputs, "data896", 448),
                "896": previous.original("data896"),
            }
            detail = {
                t: {
                    "correct": v["correct"],
                    "relative_to_896": paired(v, values["896"]),
                }
                for t, v in values.items()
            }
            frozen_json(FOLDER / "data896-curve.json", detail)
            print("Verified archived learning curve", detail, flush=True)
        elif action == "control":
            early(rt, inputs, "data896")
        elif action != "prefix":
            raise ValueError("unexpected task")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "actions",
        choices=(
            "prefix",
            "control",
            "previous",
            "history",
            "live",
            "memory",
            "curve",
            "gate",
        ),
        nargs="+",
    )
    params = cli.parse_args()
    with (DEST / ".serial_lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(params.actions)
