"""Reduce exact loser-screen cost using signed margins from *other* saved students.

Development only. Every input is a recorded A–D distribution. No new labels
reach the model and an ordering never decides promotion.
"""

import json
from math import isfinite
from pathlib import Path
from statistics import mean, median

from audit_joint2_shortcuts import ARMS, SPLITS, first_decision, ordered_indices
from report_joint2_content import ARM, OUT, ROOTS, evidence, require, save, sha

DEST = OUT / "throughput" / "margin-order"
LEADER = "data896"


def hit(row):
    return row["gold"] == row["choice"]


def margin(row):
    """Gold logit minus the best alternative. More negative means a harder question."""
    values = row["logits"]
    require(
        len(values) == 4
        and all(map(isfinite, values))
        and row["choice"] == "ABCD"[values.index(max(values))],
        "unexpected answer logits",
    )
    j = "ABCD".index(row["gold"])
    return values[j] - max(values[:j] + values[j + 1 :])


def identity(questions):
    return [(q["id"], q["gold"]) for q in questions]


def orders(archives, t2, leader):
    """All input rows are earlier reference models. The challenger is absent."""
    ids = identity(t2)
    require(
        ids
        and len({p[0] for p in ids}) == len(ids)
        and leader in archives
        and all(identity(v) == ids for v in archives.values()),
        "different questions",
    )
    incumbent = archives[leader]
    keys = []
    for i, question in enumerate(incumbent):
        margins = [margin(v[i]) for v in archives.values()]
        correct = sum(hit(v[i]) for v in archives.values())
        avg = mean(margins)
        keys.append(
            {
                "incumbent": (margin(question),),
                "mean_margin": (avg,),
                "consensus": (correct, avg),
                "median_margin": (median(margins),),
                "consensus_t2": (correct, hit(t2[i]), avg),
            }
        )
    results = {
        "original": list(range(len(ids))),
        "two_references": ordered_indices(incumbent, t2),
    }
    for name in keys[0]:
        results[name] = sorted(range(len(ids)), key=lambda i, name=name: keys[i][name])
    return results


def trial(rows, target, permutation):
    require(sorted(permutation) == list(range(len(rows))), "invalid permutation")
    seen, wins = first_decision([int(hit(rows[i])) for i in permutation], target)
    require(wins == (sum(map(hit, rows)) > target), "different decision")
    return {"seen": len(rows) if wins else seen, "leader_beaten": wins}


def replay(archive, t2, leader):
    target = sum(map(hit, archive[leader]))
    costs = {}
    for name, rows in archive.items():
        if name == leader:
            continue
        references = {k: v for k, v in archive.items() if k != name}
        history = orders(references, t2, leader)
        require(identity(rows) == identity(t2), "wrong candidate rows")
        costs[name] = {
            k: trial(rows, target, perm)["seen"] for k, perm in history.items()
        }
    return {
        "correct_to_beat": target,
        "questions": len(t2),
        "leave_one_challenger_out": costs,
        "mean_questions": {
            k: mean(v[k] for v in costs.values()) for k in next(iter(costs.values()))
        },
    }


def read_models():
    records = {k: [q for s in SPLITS for q in evidence(s, k)] for k in (*ARMS, "t2")}
    t2 = records.pop("t2")
    require(len(t2) == 439 and sum(map(hit, records[LEADER])) == 334, "wrong archive")
    return records, t2


def commit():
    data, t2 = read_models()
    DEST.mkdir(exist_ok=True)
    plan = {
        "source": sha(Path(__file__)),
        "development_ids": [x["id"] for x in t2],
        "ranked_ids": [t2[i]["id"] for i in orders(data, t2, LEADER)["mean_margin"]],
        "prior_raws": {k: sha(ROOTS[k] / ARM / "RAW-896.pt") for k in data},
        "algorithm": "Sort by ascending mean gold logit minus best other logit across six existing 896-step students. Use only on new challengers with disjoint checkpoints. Break ties in development order.",
        "selection": "Only stop when the maximum possible correct count cannot beat the completed reference. Complete every possible winner. Retain full results when requested.",
    }
    cost = replay(data, t2, LEADER)
    result = {
        **cost,
        "qualification": "Retrospective comparison of records at update 896. Each trial omits the challenger and uses five other students. Several orderings explored. Costs are question counts, with no speed guarantee on new models.",
    }
    for name, record in (("order", plan), ("replay", result)):
        save(
            DEST / f"{name}.json", json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
    print("Verified exact question costs", cost["mean_questions"])


def read_order(questions, raw):
    plan = json.loads((DEST / "order.json").read_text())
    ids = [item["id"] for item in questions]
    require(
        ids == plan["development_ids"]
        and len(set(ids)) == len(ids) == 439
        and sorted(ids) == sorted(plan["ranked_ids"])
        and sha(raw) not in plan["prior_raws"].values()
        and plan["source"] == sha(Path(__file__)),
        "cannot reuse this order on a different panel or a contributing checkpoint",
    )
    positions = {name: i for i, name in enumerate(ids)}
    return [positions[name] for name in plan["ranked_ids"]]


if __name__ == "__main__":
    commit()
