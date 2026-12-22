"""Exact one-sided development screen using a frozen order from prior models."""

import argparse
import fcntl
from pathlib import Path

import exact_joint2_screen as full
import margin_order_joint2 as cost
import native_joint2_layout as layout
import strict_joint2_gate as gate
import torch
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from diagnose_joint2_errors import table
from probe_joint2_transfer import outcome
from reasoning_benchmark import paired
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import loader
from search_checkpoint_alpha import score


def evaluate_one_by_one(rows, raw, incumbent, out, predict, *, finish):
    """Pass prediction only the index, never the key, margin or incumbent outcome."""
    order = cost.read_order(rows, raw)
    total = len(order)
    require(
        outcome(rows) == incumbent and total == len(rows), "incorrect reference answers"
    )
    target = incumbent["correct"]
    out.mkdir(exist_ok=True)
    frozen_json(
        out / "plan.json",
        {
            "raw": digest(raw),
            "target": target,
            "total": total,
            "order": digest(cost.DEST / "order.json"),
            "evaluator": digest(Path(__file__)),
            "decision_rule": digest(Path(gate.__file__)),
        },
    )
    hits = 0
    items = []
    for j, i in enumerate(order):
        if not finish and gate.cannot_improve(total, target, j, hits):
            break
        p = out / f"{i:03d}.json"
        if not p.exists():
            frozen_json(p, predict(i))
        ans = read(p)
        require(
            cost.identity([ans]) == cost.identity([rows[i]]), "row identity mismatch"
        )
        cost.margin(ans)
        items.append(ans)
        hits += int(cost.hit(ans))
    decision, result = gate.summarize(items, order, total, target)
    frozen_json(out / ("complete.json" if result else "bound.json"), decision)
    return decision, result


@torch.no_grad()
def run(*, finish):
    rows, archive = table()
    full.plan(rows)
    panel = full.FOLDER / "112"
    dest = cost.DEST / "history-112"
    old = read(panel / "data896.json")
    raw = verified_raw(full.HISTORY / full.ARM, 112)
    require(
        old["raw"] == digest(verified_raw(full.ROOTS["data896"] / full.ARM, 112))
        and digest(raw) == read(full.HISTORY / "proof/screen.json")["raw_sha256"],
        "different screen",
    )
    reference = old["outcome"]
    if (panel / "history.json").exists():
        check = read(panel / "history.json")
        require(check["raw"] == digest(raw), "different screen archive")
        answers = check["outcome"]["items"]
        decision, b = evaluate_one_by_one(
            reference["items"],
            raw,
            reference,
            dest,
            lambda i: answers[i],
            finish=finish,
        )
    else:
        rt, inputs = layout.open_panel(rows, full.CACHE)
        full.validate(rt, inputs, archive)
        slider, meta = loader("history")(raw, rt.model.model)
        try:
            require(meta["steps"] == 112 and meta["ema_decay"] is None, "wrong RAW")

            def predict(i):
                guard(rt.device)
                return score(rt, slider, 1.0, [inputs[i]], 1)["items"][0]

            decision, b = evaluate_one_by_one(
                reference["items"], raw, reference, dest, predict, finish=finish
            )
        finally:
            slider.close()
    print("Verified exact ordered screen", decision, flush=True)
    if b is None:
        return
    frozen_json(panel / "history.json", {"outcome": b, "raw": digest(raw)})
    a = reference
    record = {
        "counts": {"data896": a["correct"], "history": b["correct"]},
        "promoted": decision["strict_win"],
        "raw_sha256": digest(raw),
        "control_raw_sha256": old["raw"],
        "pairs": paired(b, a),
        "total": 439,
        "step": 112,
        "serial": True,
        "plan": digest(full.FOLDER / "design.json"),
    }
    frozen_json(full.HISTORY / "proof/decision.json", record)
    print("Verified history decision", record, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--finish",
        action="store_true",
        help="Finish losing candidates to measure the full score too.",
    )
    opts = ap.parse_args()
    with (full.DEST / ".serial_lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(finish=opts.finish)
