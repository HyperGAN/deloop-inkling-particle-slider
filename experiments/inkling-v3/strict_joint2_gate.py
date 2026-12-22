"""An exact one-sided screen for challengers to an existing ARC score.

This can reject an inferior or tied candidate before the last forward.
Only a full score can promote a winner. Labels never enter the model.
"""

from pathlib import Path

import torch
from audit_joint2_shortcuts import first_decision, ordered_indices
from compare_joint2_v20 import require
from probe_joint2_transfer import outcome
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from search_checkpoint_alpha import score


def cannot_improve(n, target, seen, hits):
    if not (0 <= target <= n and 0 <= hits <= seen <= n):
        raise ValueError("invalid trial counts")
    return hits + (n - seen) <= target


def summarize(items, permutation, total, target):
    completed = len(items)
    correct = [int(q["choice"] == q["gold"]) for q in items]
    hits = sum(correct)
    blocked = cannot_improve(total, target, completed, hits)
    require(completed == total or blocked, "unresolved partial evaluation")
    decision = {
        "seen": completed,
        "correct_observed": hits,
        "total": total,
        "incumbent": target,
        "lower": hits,
        "upper": hits + total - completed,
        "strict_win": not blocked,
        "complete": completed == total,
    }
    if completed < total:
        return decision, None
    how_soon, win = first_decision(correct, target)
    require(
        win == decision["strict_win"] and sorted(permutation) == list(range(total)),
        "wrong stopping decision",
    )
    decision["first_decidable"] = how_soon
    order = [None] * total
    for i, item in zip(permutation, items, strict=True):
        order[i] = item
    return decision, outcome(order)


@torch.no_grad()
def evaluate(rt, inputs, case, incumbent, t2, folder, *, finish=False):
    name, raw, tick, strength, passes, bridges, load = case
    require(
        (strength, passes, bridges) == (1.0, 1, 1) and tick in (112, 448, 896),
        "wrong screen",
    )
    total = len(inputs)
    reference = incumbent["items"]
    target = incumbent["correct"]
    require(
        outcome(reference) == incumbent
        and total == 439
        and [(q["id"], q["gold"]) for q in reference] == [p[:2] for p in inputs],
        "different development questions or reference",
    )
    permutation = ordered_indices(reference, t2)
    dest = folder / f"{name}-ordered"
    dest.mkdir(exist_ok=True)
    sha = digest(raw)
    require(
        sha == read(raw.with_name(f"fidelity-{tick}.json"))["raw_sha256"],
        "wrong checkpoint",
    )
    frozen_json(
        dest / "plan.json",
        {
            "raw": sha,
            "total": total,
            "step": tick,
            "reference": target,
            "order": [inputs[i][0] for i in permutation],
            "source": digest(Path(__file__)),
            "ordering": digest(Path(__file__).with_name("audit_joint2_shortcuts.py")),
            "rule": "Only reject when taking every remaining point cannot beat the incumbent. Use the full score for a win.",
        },
    )
    slider, meta = load(raw, rt.model.model)
    try:
        require(meta["steps"] == tick and meta["ema_decay"] is None, "wrong RAW")
        items = []
        hits = 0
        for j, i in enumerate(permutation):
            if not finish and cannot_improve(total, target, j, hits):
                break
            path = dest / f"{j:03d}.json"
            if not path.exists():
                guard(rt.device)
                row = score(rt, slider, strength, [inputs[i]], passes)["items"][0]
                frozen_json(path, row)
            row = read(path)
            require((row["id"], row["gold"]) == inputs[i][:2], "wrong item")
            hits += int(row["choice"] == row["gold"])
            items.append(row)
    finally:
        slider.close()
    decision, result = summarize(items, permutation, total, target)
    frozen_json(dest / ("complete.json" if result else "bound.json"), decision)
    return decision, result
