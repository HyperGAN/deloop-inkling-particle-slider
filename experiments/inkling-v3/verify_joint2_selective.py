"""Paired, batch-one timing and full ARC replay on the unchanged 896-step slider."""

import json
import os
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

import evaluate_arc as arc
import inkling_deloop as ink
import torch
from huggingface_hub import get_token

import audit_joint2_selective as audit
import joint2_selective as route
import late_controller as late

DEST = audit.OUT / "live"
PLAN = audit.OUT / "routing.json"
HERE = Path(__file__).resolve().parent
EXPECTED = "065759d84a0d7d5037aaf234eb2d893e8acb1360c8daeec628206c6f437aa43b"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def prepare():
    check(
        not get_token()
        and not any(
            find_spec(k) for k in ("particle_sliders", "particlegan", "deloop_inkling")
        ),
        "Use the isolated inference environment",
    )
    protocol = audit.read(PLAN)
    check(
        audit.sha(PLAN) == EXPECTED and protocol == audit.calibrate(), "Changed policy"
    )
    check(
        {str(p): x for p, x in route.CUTS.items()}
        == protocol["thresholds"]["separate"],
        "Threshold mismatch",
    )
    DEST.mkdir(exist_ok=True)
    plan = {
        "lock": EXPECTED,
        "source": {
            p.name: audit.sha(p)
            for p in (
                Path(__file__),
                HERE / "joint2_selective.py",
                HERE / "late_controller.py",
            )
        },
        "system": "new 896 at 0 then 0.75, calibration target 20 percent. Reuse native pass 1. If needed run native passes 2 and 3 plus tail unmodified.",
        "timing": "CUDA synchronize around choice scoring with pre-encoded prompts. Include input transfer, hooks, selection and .tolist(). No model or adapter load, tokenization, scoring labels, disk or decoding. All 64 predetermined anchors at batch 1 with alternating order against T3 and rotating positions for the fixed slider. Validation warmups on both branches. Overall cost uses sum of paired prompt times.",
        "indices": protocol["timing_indices"],
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "training_updates": 0,
    }
    audit.save(DEST / "plan.json", plan)
    return plan


def fixed(model, state, ids, letters):
    with late.late_only(model, state):
        return ink.last_logits(model, ids)[letters].tolist()


def measure(model, state, ids, letters, key):
    torch.cuda.synchronize()
    start = perf_counter()
    if key == "route":
        result = route.score(model, state, ids, letters)
    elif key == "native":
        result = {"logits": ink.last_logits(model, ids)[letters].tolist()}
    elif key == "fixed":
        result = {"logits": fixed(model, state, ids, letters)}
    else:
        raise ValueError(key)
    torch.cuda.synchronize()
    duration = perf_counter() - start
    check(
        model.model.config.loop_num_passes == 3
        and not getattr(model.model, "_joint2_active", False),
        "Context leak",
    )
    return {"result": result, "seconds": duration}


def order(j):
    arms = ["native", "route"] if j % 2 else ["route", "native"]
    arms.insert(j % 3, "fixed")
    return arms


def commit_row(path, row):
    check(not path.exists(), "Refuse to overwrite benchmark data")
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(row, allow_nan=False) + "\n")
    temp.replace(path)


def confirm(records, indices, cases):
    # Answers are recorded first. Only then open the reference outputs.
    prior = audit.archive("pooled", "separate")
    native = audit.archive("pooled", "t3")
    decisions = audit.read(audit.OUT / "pooled.json")["primary"]
    totals = {
        "n": len(indices),
        "routed": 0,
        "correct": 0,
        "gained": 0,
        "lost": 0,
        "exact_initial_logits": 0,
        "exact_fallback_logits": 0,
        "blocks": 0,
    }
    for i in indices:
        r = records[i]
        q = decisions[i]
        candidate = r["events"]["route"]["result"]
        check(
            r["id"]
            == q["id"]
            == prior[i]["id"]
            == native[i]["id"]
            == cases[i][3]["id"],
            "Case identity",
        )
        check(
            all(candidate[k] == q[k] for k in ("gap", "rerun", "choice")),
            f"Different decision {i}",
        )
        check(candidate["first"] == prior[i]["logits"], f"First logits {i}")
        use = candidate["rerun"]
        ref = native[i] if use else prior[i]
        check(
            candidate["logits"] == ref["logits"]
            and candidate["choice"] == ref["choice"]
            and candidate["blocks"] == (66 if use else 36),
            f"Final scores {i}",
        )
        if "fixed" in r["events"]:
            check(
                r["events"]["fixed"]["result"]["logits"] == prior[i]["logits"]
                and r["events"]["native"]["result"]["logits"] == native[i]["logits"],
                f"Control mismatch {i}",
            )
        y = cases[i][2]
        correct = candidate["choice"] == y
        previous = prior[i]["choice"] == y
        totals["correct"] += correct
        totals["routed"] += use
        totals["blocks"] += candidate["blocks"]
        totals["gained"] += correct and not previous
        totals["lost"] += previous and not correct
        totals["exact_initial_logits"] += 4
        totals["exact_fallback_logits"] += 4 * use
    return totals


@torch.no_grad()
def main():
    plan = prepare()
    phash = audit.sha(DEST / "plan.json")
    model, tok = ink.load_base(Path(os.environ["BASE"]), "cuda:0")
    state = route.load(model)
    val = arc.load_panel("validation", Path(os.environ["VALFILE"]))
    for i in (51, 54):
        ids, letters = ink.encode_question(tok, *val[i][:2])
        for key in ("native", "fixed", "route"):
            measure(model, state, ids, letters, key)
    rows = arc.load_panel("pooled", Path(os.environ["TESTFILE"]))
    anchors = plan["indices"]
    check(len(set(anchors)) == 64 and len(rows) == 942, "Panel changed")
    queue = anchors + [i for i in range(len(rows)) if i not in set(anchors)]
    records = {}
    print("Ready. Device", plan["gpu"], "frozen", phash, flush=True)
    for j, i in enumerate(queue):
        question, options, _, meta = rows[i]
        path = DEST / f"{i:03d}.json"
        arms = order(j) if j < len(anchors) else ["route"]
        if not path.exists():
            ids, letters = ink.encode_question(tok, question, options)
            events = {k: measure(model, state, ids, letters, k) for k in arms}
            commit_row(
                path,
                {
                    "plan": phash,
                    "index": i,
                    "id": meta["id"],
                    "tokens": len(ids),
                    "events": events,
                },
            )
        row = audit.read(path)
        check(
            row["id"] == meta["id"]
            and row["index"] == i
            and row["plan"] == phash
            and list(row["events"]) == arms,
            "Changed live plan",
        )
        records[i] = row
        if j + 1 == len(anchors):
            report = confirm(records, anchors, rows)
            report["total_seconds"] = {
                k: sum(records[i]["events"][k]["seconds"] for i in anchors)
                for k in ("fixed", "route", "native")
            }
            audit.save(DEST / "timing.json", report)
            print("Paired", report, flush=True)
        if j + 1 in (236, 471, 707, 942):
            print(f"Saved {j + 1}/942", flush=True)
    report = confirm(records, range(len(rows)), rows)
    report["total_seconds"] = sum(
        records[i]["events"]["route"]["seconds"] for i in range(len(rows))
    )
    audit.save(DEST / "summary.json", report)
    print("Final", report, flush=True)


if __name__ == "__main__":
    main()
