"""Test a fixed margin rule with frozen Joint2 answers. No training or new labels.

Run 'lock' first. The rule uses only the first model's four validation logits.
Replay uses archived answers and checks them against the public logit digests.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import evaluate_two_pass as ev

OUT = Path(os.environ["NEXT"])
NEW = Path(os.environ["NEW"])
LARGE = Path(os.environ["LARGE"])
BUDGETS = (5, 10, 20, 30)
ROUTES = [
    ("separate", "t3", 36, 30, 48),
    ("one-pass", "separate", 24, 30, 36),
    ("one-pass", "t3", 24, 42, 48),
]
PRIMARY = ("separate", "t3", 20)
RELEASE_SHA = "5bf6126dcf4150b3f1a17b5ecc536c34949a6722d6ed3c4ea37e6ff709f4dfd8"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, doc):
    data = json.dumps(doc, indent=2, allow_nan=False) + "\n"
    if path.exists():
        ev.check(path.read_text() == data, f"refusing to change {path}")
    else:
        with path.open("x") as f:
            f.write(data)


def gap(logits):
    if len(logits) != 4 or not all(math.isfinite(x) for x in logits):
        raise ValueError("Expected finite A-D scores")
    v = sorted(logits, reverse=True)
    return v[0] - v[1]


def cut(values, pct):
    k = round(pct * len(values) / 100)
    if not 0 < k < len(values):
        raise ValueError("Unusable calibration count")
    return sorted(values)[k - 1]


def paths(panel):
    if panel == "validation":
        return {
            "separate": [NEW / "two-pass/validation/separate/0-0.75/answer.json"],
            "one-pass": [NEW / "final-validation/0.5/answer.json"],
            "t3": [LARGE / "arc/validation/t3/answer.json"],
        }
    if panel == "pooled":
        return {
            "separate": [NEW / "two-pass/test/separate/0-0.75/answer.json"],
            "one-pass": [NEW / "replication-896/latest-0.5/answer.json"],
            "t3": [LARGE / f"arc/{sub}/t3/answer.json" for sub in ("known", "fresh")],
        }
    raise ValueError(panel)


def archive(panel, key):
    rows = [r for f in paths(panel)[key] for r in read(f)["items"]]
    target = read(ev.EVIDENCE / "scores.json")[panel][key]
    ev.check(
        len(rows) == target["n"] and ev.logit_hash(rows) == target["logits_sha256"],
        "archived logits differ",
    )
    return rows


def calibrate():
    path = ev.ROOT / "SHA256SUMS"
    ev.check(sha(path) == RELEASE_SHA, "unexpected release")
    for line in path.read_text().splitlines():
        ev.check(sha(ev.ROOT / line[66:]) == line[:64], "modified release")
    settings = {}
    for name in ("separate", "one-pass"):
        # No key, correctness, agreement or teacher scores enter calibration.
        gaps = [gap(r["logits"]) for r in archive("validation", name)]
        settings[name] = {str(p): cut(gaps, p) for p in BUDGETS}
    return {
        "source": sha(Path(__file__)),
        "release_manifest": RELEASE_SHA,
        "primary": list(PRIMARY),
        "rule": "Escalate when the best A-D logit minus second best is <= threshold. Threshold is the round(p*n/100)th smallest validation gap. No labels, teacher results, test re-ranking, or per-test budget adjustment.",
        "routes": [list(r) for r in ROUTES],
        "columns": [
            "first",
            "fallback",
            "first_layers",
            "extra_if_prefix_reused",
            "extra_if_rerun",
        ],
        "thresholds": settings,
        "panels": {"validation": 247, "pooled": 942, "previous": 768, "last": 174},
        "timing": "64 evenly spaced test indices for paired checkout, alternating order with native T3. Report both overall time ratio and actual number routed. Test all 942 decisions against the archive before making any deployment claim.",
        "timing_indices": [round(i * 941 / 63) for i in range(64)],
        "caveat": "All questions have been used before. This is a diagnostic reuse of the published panel. No new training or checkpoint selection.",
    }


def simulate(panel, protocol):
    rows = {name: archive(panel, name) for name in paths(panel)}
    cases = ev.arc.load_panel(
        panel, Path(os.environ["VALFILE" if panel == "validation" else "TESTFILE"])
    )
    meta = ev.archived(panel, cases)
    target = [c[2] for c in cases]
    for name, data in rows.items():
        for r, m, y in zip(data, meta, target, strict=True):
            ev.check(
                r["id"] == m["id"]
                and r["choice"]
                == m[name]
                == "ABCD"[r["logits"].index(max(r["logits"]))]
                and r["gold"] == y,
                "row mismatch",
            )

    def choices(k):
        return [r["choice"] for r in rows[k]]

    def hits(answers):
        return [a == b for a, b in zip(answers, target, strict=True)]

    teacher = choices("t3")
    summary = []
    report = {}
    for first, second, before, shared, full in ROUTES:
        a, b = choices(first), choices(second)
        margins = [gap(r["logits"]) for r in rows[first]]
        for p in BUDGETS:
            threshold = protocol["thresholds"][first][str(p)]
            route = [v <= threshold for v in margins]
            out = [z if f else x for x, z, f in zip(a, b, route, strict=True)]
            paired = ev.paired(hits(out), hits(a))
            n = len(cases)
            summary.append(
                {
                    "primary": (first, second, p) == PRIMARY,
                    "first": first,
                    "second": second,
                    "budget": p,
                    "threshold": threshold,
                    "n": n,
                    "routed": sum(route),
                    "correct": sum(hits(out)),
                    "accuracy": sum(hits(out)) / n,
                    "paired": paired,
                    "vs_t3": ev.paired(hits(out), hits(teacher)),
                    "agrees_t3": sum(c == t for c, t in zip(out, teacher, strict=True)),
                    "layer_counts_shared": before + shared * sum(route) / n,
                    "layer_counts_rerun": before + full * sum(route) / n,
                    "first768": sum(hits(out)[:768]) if panel == "pooled" else None,
                    "last174": sum(hits(out)[768:]) if panel == "pooled" else None,
                    "random_expected_net": sum(route)
                    * (sum(hits(b)) - sum(hits(a)))
                    / n,
                }
            )
            print(
                panel,
                first,
                second,
                p,
                "sent",
                sum(route),
                "got",
                sum(hits(out)),
                "gains",
                paired["gained"],
                "losses",
                paired["lost"],
                "layers",
                round(summary[-1]["layer_counts_shared"], 2),
                flush=True,
            )
            if (first, second, p) == PRIMARY:
                report = [
                    {"id": m["id"], "gap": v, "rerun": f, "choice": c}
                    for m, v, f, c in zip(meta, margins, route, out, strict=True)
                ]
    return summary, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("lock", "score"))
    args = p.parse_args()
    lock = OUT / "routing.json"
    protocol = calibrate()
    if args.action == "lock":
        save(lock, protocol)
        print(sha(lock), protocol["thresholds"])
        return
    ev.check(read(lock) == protocol, "missing or changed plan")
    for panel in ("validation", "pooled"):
        stats, answers = simulate(panel, protocol)
        save(
            OUT / f"{panel}.json",
            {"lock": sha(lock), "scores": stats, "primary": answers},
        )


if __name__ == "__main__":
    main()
