"""Recount each privileged intervention from the archived logits without a model."""

import hashlib
import json
import math
from pathlib import Path

from experiment_paths import RUNS

PUBLISHED = RUNS / "inkling-joint2-v21-data1792-1792"
ROOT = RUNS / "inkling-joint2-v21-controller-sweep"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(gate, why):
    if not gate:
        raise ValueError(why)


def correct(row):
    y = row["logits"]
    verify(
        len(y) == 4
        and all(map(math.isfinite, y))
        and "ABCD"[y.index(max(y))] == row["choice"],
        "invalid logits or choice",
    )
    return row["choice"] == row["gold"]


def case(arm, rows, teacher, reference, summary):
    verify(len(rows) == len(teacher) == len(reference) == 247, "wrong diagnostic panel")
    modes = ("learned", "history", "all", "both")
    masks = {m: set() for m in modes}
    native = set()
    ids = set()
    for i, (packet, t, ref) in enumerate(zip(rows, teacher, reference, strict=True)):
        verify(
            packet["learned"] == ref
            and set(packet) == set(modes)
            and all(
                (x["id"], x["gold"]) == (t["id"], t["gold"]) for x in packet.values()
            ),
            "unpaired answers",
        )
        ids.add(t["id"])
        if correct(t):
            native.add(i)
        for k in modes:
            if correct(packet[k]):
                masks[k].add(i)
    verify(
        len(ids) == len(teacher) and len(native) == 236,
        "wrong teacher or duplicate question",
    )
    base = masks["learned"]
    output = {}
    for k, c in masks.items():
        s = summary[k]
        matched = sum(
            p[k]["choice"] == t["choice"] for p, t in zip(rows, teacher, strict=True)
        )
        verify(
            (len(c), matched, len(native - c), len(c - native))
            == (
                s["correct"],
                s["teacher_agreement"],
                s["teacher_only"],
                s["student_only"],
            )
            and (len(c - base), len(base - c))
            == (s["vs_learned"]["gained"], s["vs_learned"]["lost"]),
            "published diagnostic changed",
        )
        output[k] = {
            "correct": len(c),
            "gained": len(c - base),
            "lost": len(base - c),
            "matches_t3": matched,
            "only_t3_correct": len(native - c),
            "only_student_correct": len(c - native),
        }
    gained = masks["both"] - base
    h, e = masks["history"], masks["all"]
    output["rescues"] = {
        "both_singles_worked": len(gained & h & e),
        "only_layer_11_worked_alone": len((gained & h) - e),
        "only_layer_17_worked_alone": len((gained & e) - h),
        "required_both": len(gained - h - e),
    }
    verify(sum(output["rescues"].values()) == len(gained), "incomplete decomposition")
    return output


def main():
    arc = PUBLISHED / "arc"
    signals = PUBLISHED / "controller-diagnostic"
    plan = read(signals / "plan.json")
    results = read(signals / "summary.json")
    validation = arc / "validation/outcomes.json"
    totals = read(validation)
    verify(
        plan["selection"] == sha(arc / "decision.json")
        and plan["scores"] == sha(validation)
        and plan["panel"] == read(ROOT / "protocol.json")["validation_sha256"]
        and plan["raw"] == read(arc / "decision.json")["raw"]
        and plan["optimizer_updates"] == 0
        and plan["source"] == sha(Path(__file__).with_name("memory_joint2_scale.py")),
        "wrong diagnostic identity",
    )
    report = {
        "protocol": sha(signals / "plan.json"),
        "reference": sha(validation),
        "n": 247,
        "teacher": 236,
        "diagnostic_only": True,
        "systems": {},
    }
    for name, strengths in plan["arms"].items():
        for strength in strengths:
            key = f"{name}-{strength:g}"
            rows = [read(signals / f"{key}-{i:03d}.json") for i in range(247)]
            report["systems"][key] = case(
                key, rows, totals["t3"]["items"], totals[key]["items"], results[key]
            )
    output = ROOT / "proof/privileged-control.json"
    if output.exists():
        verify(read(output) == report, "recount changed")
    else:
        with output.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    print(json.dumps(report["systems"]["longer-1"], indent=2))


if __name__ == "__main__":
    main()
