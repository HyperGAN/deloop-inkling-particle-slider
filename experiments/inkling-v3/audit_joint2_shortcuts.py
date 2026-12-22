"""What does cutting the ARC panel cost? Replay archived 896-step answers without any fitting."""

import json
from pathlib import Path

import numpy as np
from report_joint2_content import OUT, evidence, paired_interval, require, save, sha

ARMS = ("fixed", "rotated", "content", "wide", "data896", "mixed")
COUNTS = (24, 48, 96, 192, 247, 320, 384, 439)
SPLITS = ("separate96", "audit96", "validation")
DRAWS = 20000
SEED = 18


def answer_vector(items):
    return np.array([x["choice"] == x["gold"] for x in items], dtype=int)


def first_decision(correct, target):
    """Fewest evaluated items required to decide a strict win against a known score."""
    n = len(correct)
    if not n or not 0 <= target <= n or not set(correct) <= {0, 1}:
        raise ValueError("invalid answers or reference")
    if target == n:
        return 0, False
    count = 0
    for i, value in enumerate(correct, 1):
        count += int(value)
        if count > target:
            return i, True
        if count + n - i <= target:
            return i, False
    raise AssertionError("incomplete decision")


def gap(x):
    order = sorted(x["logits"])
    return order[-1] - order[-2]


def ordered_indices(incumbent, t2):
    require(
        [(i["id"], i["gold"]) for i in incumbent] == [(i["id"], i["gold"]) for i in t2],
        "different questions",
    )
    return sorted(
        range(len(t2)),
        key=lambda j: (
            incumbent[j]["choice"] == incumbent[j]["gold"],
            t2[j]["choice"] == t2[j]["gold"],
            gap(incumbent[j]),
            j,
        ),
    )


def sample_sensitivity(matrix, counts=COUNTS, draws=DRAWS):
    """Matched samples without replacement. Ties are reported, never awarded."""
    rng = np.random.default_rng(SEED)
    n = matrix.shape[0]
    if any(m < 1 or m > n for m in counts):
        raise ValueError("invalid subset")
    ordered = np.argsort(-matrix.sum(0))
    first, second = ordered[:2]
    patterns, freq = np.unique(matrix, axis=0, return_counts=True)
    require(matrix[:, first].sum() > matrix[:, second].sum(), "requires one leader")
    stats = {}
    for m in counts:
        outcomes = rng.multivariate_hypergeometric(freq, m, size=draws) @ patterns
        leader = outcomes[:, first]
        top = outcomes[:, ordered[1:]].max(1)
        runner = outcomes[:, second]
        stats[str(m)] = {
            "unique_leader": float(np.mean(leader > top)),
            "tie_at_top": float(np.mean(leader == top)),
            "loss": float(np.mean(leader < top)),
            "beats_second": float(np.mean(leader > runner)),
            "ties_second": float(np.mean(leader == runner)),
            "behind_second": float(np.mean(leader < runner)),
        }
    return stats


def summarize():
    outputs = {
        name: [r for k in SPLITS for r in evidence(k, name)] for name in (*ARMS, "t2")
    }
    reference = [(row["id"], row["gold"]) for row in outputs["data896"]]
    require(
        len(reference) == len(set(reference)) == 439
        and all(
            [(r["id"], r["gold"]) for r in v] == reference for v in outputs.values()
        ),
        "bad row match",
    )
    y = {name: answer_vector(outputs[name]) for name in ARMS}
    totals = {k: int(v.sum()) for k, v in y.items()}
    matrix = np.stack(list(y.values()), axis=1)
    leader, second = sorted(totals, key=totals.get, reverse=True)[:2]
    bench = totals[leader]
    permutation = ordered_indices(outputs[leader], outputs["t2"])
    bounds = {}
    for k, v in y.items():
        if k == leader:
            continue
        count, win = first_decision(v[permutation], bench)
        require(win == (totals[k] > bench), "unsafe elimination")
        bounds[k] = {
            "plain": first_decision(v, bench)[0],
            "incumbent_misses_first": count,
            "strict_win": win,
        }
    result = {
        "step": 896,
        "n": 439,
        "models": totals,
        "leader": leader,
        "second": second,
        "paired": paired_interval(outputs[leader], outputs[second]),
        "draws": DRAWS,
        "seed": SEED,
        "sample": sample_sensitivity(matrix),
        "bound": bounds,
        "note": "Retrospective, conditional on these six endpoints. Subsets use the same questions across arms. The incumbent is the full-set leader. Early rejection times describe losing challenges only. A future candidate is still evaluated on every example for a full score.",
        "optimization_steps": 0,
        "inference_calls": 0,
        "source": sha(Path(__file__)),
    }
    path = OUT / "throughput/subset-cost.json"
    save(path, json.dumps(result, indent=2) + "\n")
    print("Verified small-panel sensitivity", totals, result["paired"], flush=True)
    print(
        "Unique winner rates",
        {k: round(v["unique_leader"], 3) for k, v in result["sample"].items()},
        flush=True,
    )
    print("Exact strict-win decision times", bounds, flush=True)


if __name__ == "__main__":
    summarize()
