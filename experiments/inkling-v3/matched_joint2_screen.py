"""Bound a new one-pass challenger against data896 at the *same* update.

Run on a qualified RAW or repeat a saved development comparison. Always evaluate
the whole panel before returning a win. No answer keys enter model inputs.
"""

import argparse
import fcntl
from pathlib import Path

import exact_joint2_screen as full
import margin_order_joint2 as margin
import native_joint2_layout as layout
import torch
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from diagnose_joint2_errors import table
from probe_joint2_transfer import outcome
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from search_checkpoint_alpha import score
from strict_joint2_gate import cannot_improve, summarize

from deloop_inkling.train import load_checkpoint


def bounded(reference, predict, *, finish=False):
    rows = reference["items"]
    require(outcome(rows) == reference, "invalid reference outcome")
    n = len(rows)
    target = reference["correct"]
    order = sorted(range(n), key=lambda i: margin.margin(rows[i]))
    answers = []
    hits = 0
    for i in order:
        if not finish and cannot_improve(n, target, len(answers), hits):
            break
        item = predict(i)
        require(
            (item["id"], item["gold"]) == (rows[i]["id"], rows[i]["gold"]),
            "unmatched development case",
        )
        margin.margin(item)
        hits += int(margin.hit(item))
        answers.append(item)
    return summarize(answers, order, n, target)


def reference_at(tick):
    if tick == 896:
        return full.previous.original("data896")
    rec = read(full.FOLDER / str(tick) / "data896.json")
    require(
        rec["raw"] == digest(verified_raw(full.ROOTS["data896"] / full.ARM, tick)),
        "incorrect reference hash",
    )
    return rec["outcome"]


@torch.no_grad()
def run(path, finish):
    meta = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["run"]
    tick = meta["steps"]
    require(
        tick in (112, 448, 896)
        and path.resolve() == verified_raw(path.parent, tick).resolve()
        and meta["student_passes"] == 1
        and meta["teacher_passes"] == 3
        and meta["ema_decay"] is None,
        "unverified RAW or budget",
    )
    reference = reference_at(tick)
    rows, archive = table()
    full.plan(rows)
    require(
        reference["total"] == 439
        and margin.identity(reference["items"]) == margin.identity(archive["t1"]),
        "wrong panel",
    )
    sha = digest(path)
    previous = full.FOLDER / str(tick)
    known = next(
        (
            data["outcome"]
            for q in previous.glob("*.json")
            if (data := read(q)).get("raw") == sha and "outcome" in data
        ),
        None,
    )
    if tick == 896:
        for name in margin.ARMS:
            if sha == digest(verified_raw(full.ROOTS[name] / full.ARM, tick)):
                known = full.previous.original(name)
    dest = margin.DEST / f"matched-{tick}-{sha[:16]}"
    dest.mkdir(parents=True, exist_ok=True)
    frozen_json(
        dest / "protocol.json",
        {
            "candidate": sha,
            "reference": digest(verified_raw(full.ROOTS["data896"] / full.ARM, tick)),
            "target": reference["correct"],
            "step": tick,
            "strength": 1.0,
            "serial": True,
            "prediction": "archived" if known is not None else "serial-native",
            "development": digest(full.FOLDER / "design.json"),
            "source": digest(Path(__file__)),
            "prior": digest(Path(margin.__file__)),
            "cache": digest(Path(layout.__file__)),
            "order": "Smallest gold logit minus largest distractor logit in the same-budget reference first.",
        },
    )
    loaded = []

    def predict(i):
        where = dest / f"item-{i:03d}.json"
        if not where.exists():
            if known is not None:
                item = known["items"][i]
            else:
                if not loaded:
                    rt, inputs = layout.open_panel(rows, full.CACHE)
                    full.validate(rt, inputs, archive)
                    adapter, _ = load_checkpoint(path, tower=rt.model.model)
                    loaded.append((rt, inputs, adapter))
                rt, inputs, adapter = loaded[0]
                guard(rt.device)
                item = score(rt, adapter, 1.0, [inputs[i]], 1)["items"][0]
            frozen_json(where, item)
        return read(where)

    try:
        decision, results = bounded(reference, predict, finish=finish)
    finally:
        if loaded:
            loaded[0][2].close()
    if results is not None:
        require(known is None or known == results, "changed archived score")
        frozen_json(dest / "outcome.json", results)
    frozen_json(dest / ("complete.json" if results else "bounded.json"), decision)
    print("Verified same-budget ruling", decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument(
        "--finish",
        action="store_true",
        help="Also complete a candidate that cannot win.",
    )
    options = parser.parse_args()
    with (full.DEST / ".serial_lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(options.raw, options.finish)
