"""Analyze two disjoint frozen-strength comparisons from cached answers only."""

import argparse
import json
import math
from pathlib import Path

from report_joint2_content import (
    ALPHA,
    ARCHIVE,
    CONFIRM,
    OUT,
    ROOTS,
    evidence,
    format_table,
    paired_interval,
    performance,
    read,
    require,
    save,
    save_csv,
    sha,
)

STUDY = OUT / "gain-study"
EQUAL = "a0.5-p0.5-g0.5"
UNIT = "a1-p1-g1"
TITLES = {
    "t1": "Native T1",
    "t2": "Native T2",
    "t3": "Teacher T3",
    "exit-1": "Exit at 1",
    "exit-0.5": "Exit at 0.5",
    EQUAL: "Distributed at 0.5",
    UNIT: "Distributed at 1",
}


def save_json(name, data):
    save(ARCHIVE / name, json.dumps(data, indent=2, allow_nan=False) + "\n")


def pmax(item):
    logits = item["logits"]
    require(
        len(logits) == 4 and all(math.isfinite(x) for x in logits), "invalid answer"
    )
    return 1 / sum(math.exp(v - max(logits)) for v in logits)


def analysis(answers):
    t = answers["t3"]
    scores = {}
    for name, items in answers.items():
        row = performance(items, t)
        require(row["n"] == 384, "unexpected panel size")
        wrong = [
            pmax(x)
            for x, y in zip(items, t, strict=True)
            if x["choice"] != x["gold"] and y["choice"] == y["gold"]
        ]
        require(len(wrong) == row["teacher_only"], "wrong subset")
        scores[name] = {**row, "teacher_only_99": sum(v >= 0.99 for v in wrong)}
    pairs = {
        key: {
            r: paired_interval(a, answers[r]) for r in (EQUAL, UNIT, "t3", "t2", "t1")
        }
        for key, a in answers.items()
        if key.startswith("a")
    }
    return {"scores": scores, "paired": pairs}


def first():
    lock = read(ALPHA / "frozen.json")
    require(
        lock["model"] == "data896"
        and lock["strength"] == 0.5
        and lock["selection_input"] == sha(ALPHA / "plan.json")
        and lock["raw"]
        == read(CONFIRM / "frozen.json")["checkpoints"]["data896"]
        == sha(ROOTS["data896"] / "anima-joint2/RAW-896.pt"),
        "changed selected RAW",
    )
    raw = read(ALPHA / "data896-alpha-0.5-confirmation.json")
    require(
        raw["config"]["checkpoint_sha256"] == lock["raw"]
        and raw["config"]["strength"] == 0.5
        and raw["config"]["panel_sha256"] == sha(CONFIRM / "panel.json"),
        "stale scalar record",
    )
    answers = {
        k: evidence("confirmation", k) for k in ("t1", "t2", "t3", "exit-1", "exit-0.5")
    }
    answers[UNIT] = evidence("confirmation", "data896")
    answers[EQUAL] = raw["outcome"]["items"]
    out = analysis(answers)
    summary = read(ALPHA / "confirmation-summary.json")
    require(
        summary["scalar"]["correct"] == out["scores"][EQUAL]["correct"],
        "wrong primary result",
    )
    val = {
        k: read(ALPHA / f"data896-alpha-{float(k):g}-validation.json")["outcome"]
        for k in lock["validation_correct"]
    }
    require(
        {k: v["correct"] for k, v in val.items()} == lock["validation_correct"],
        "wrong development results",
    )
    out["validation"] = lock["validation_correct"]
    out["paired_validation"] = paired_interval(val["0.5"]["items"], val["1.0"]["items"])
    return out


def follow():
    plan = read(STUDY / "plan.json")
    audit = read(STUDY / "audit.json")
    reserve = read(STUDY / "reserve.json")
    decision = read(STUDY / "decision.json")
    report = read(STUDY / "summary.json")
    require(
        reserve["before_primary_results"]
        and reserve["excluded_prior_ids_and_stems"] == 1823
        and reserve["panel"] == plan["new_panel"] == sha(STUDY / "panel.json")
        and plan["previous_confirmation"] == sha(CONFIRM / "panel.json")
        and plan["exclusions"] == sha(STUDY / "reserve.json")
        and plan["raw"] == read(ALPHA / "frozen.json")["raw"]
        and decision["answers"] == sha(STUDY / "validation.json")
        and decision["plan"] == sha(STUDY / "plan.json")
        and report["decision"] == sha(STUDY / "decision.json")
        and report["optimizer_updates"] == 0,
        "unlocked gain study",
    )

    def ids(q):
        return {x["id"] for x in q}

    panel = ids(read(STUDY / "panel.json"))
    require(
        len(panel) == 384
        and not panel.intersection(ids(read(CONFIRM / "panel.json")))
        and all(ids(record["items"]) == panel for record in audit.values()),
        "second audit overlap",
    )
    full = read(STUDY / "validation.json")
    grid = {"a{:g}-p{:g}-g{:g}".format(*v): v for v in plan["grid"]}
    require(
        len(grid) == len(full) == 26
        and {k: v["correct"] for k, v in full.items()} == decision["counts"],
        "unmatched gain grid",
    )
    for kind in ("active", "scalar"):
        selected = max(
            (
                k
                for k, v in grid.items()
                if min(v) > 0 and (kind == "active" or len(set(v)) == 1)
            ),
            key=decision["counts"].get,
        )
        require(
            decision["selection"][kind] == selected and selected in audit,
            "post-hoc gain choice",
        )
    answers = {k: v["items"] for k, v in audit.items()}
    out = analysis(answers)
    require(
        all(
            row["correct"] == report["scores"][k]["correct"]
            for k, row in out["scores"].items()
        ),
        "different second scores",
    )
    out["selection"] = decision["selection"]
    out["validation"] = [
        {
            "key": k,
            "attention": a,
            "prediction": p,
            "message": m,
            "correct": full[k]["correct"],
            "eligible": min(a, p, m) > 0,
            **paired_interval(full[k]["items"], full[EQUAL]["items"]),
        }
        for k, (a, p, m) in grid.items()
    ]
    return out


def scores(out):
    return format_table(
        [
            "Setting",
            "Correct",
            "Accuracy",
            "Agrees with T3",
            "T3 only",
            "Student only",
            "T3 only at ≥99% wrong",
        ],
        [
            [
                TITLES.get(k, k),
                v["correct"],
                f"{v['percentage']:.2f}%",
                v["teacher_agreement"],
                v["teacher_only"],
                v["student_only"],
                v["teacher_only_99"],
            ]
            for k, v in out["scores"].items()
        ],
    )


def delta(out, key, ref):
    v = out["paired"][key][ref]
    return f"{v['gained']} gains and {v['lost']} losses, {v['pp']:+.2f} percentage points (paired 95% interval {v['lo']:+.2f} to {v['hi']:+.2f})"


def render():
    a = first()
    b = follow()
    selected = b["selection"]
    txt = [
        "# Finding the operating strength without training",
        "All settings use the frozen step-896 rotation student trained on 896 prompts. The model selection and every gain decision were based on development results. The two confirmation panels use different ARC Challenge questions. [The main comparison](JOINT2-CONTENT.md) describes the models, training and limitations.",
        "## First decision",
        "The development leader at strength 1 was fixed before the strength search. We replayed the same checkpoint on 247 validation questions. Gains above 1 are extrapolations outside the shipped control range.",
        format_table(
            ["Strength", "Correct /247"],
            [
                [g, n]
                for g, n in sorted(
                    a["validation"].items(), key=lambda pair: float(pair[0])
                )
            ],
        ),
        "The validation winner was 0.5, with 22 gains and eight losses against 1.0. The following scores are from the first 384 disjoint questions. The final column counts cases where the teacher was correct and the student's wrong choice had at least 99% of the softmax probability over the four letters. These are conditional probabilities among the options.",
        scores(a),
        "Moving from 1 to 0.5 on this panel produced "
        + delta(a, EQUAL, UNIT)
        + ". Multiplying all four final logits by a positive constant would leave every argmax unchanged. The gain here operates inside the transformer and actually changes choices.",
        "## Separate follow-up",
        "Because 0.5 was the lowest gain in the original search, we froze an additional study before the first confirmation scores were known. We blocked all 1,823 earlier IDs and normalized question texts when selecting another 384 questions. Both stages of tuning used the same 247 validation questions. These development scores are descriptive.",
        "A scales the 24 attention updates. P scales the learned correction to the layer-5 state used to estimate previous-pass layer-17 memory. G multiplies the learned layer-specific blends that admit the native messages. At zero G, P has no effect. Common strength changes all three at once. Changing P still acts through a nonlinear prediction, so the combined effect is not a simple product.",
        "We kept all three roles positive for a proposed operating point. Zeros isolate mechanisms. Counts decide, with ties going to the first listed setting. The first ten rows are common strengths. Five of those reused earlier answers. The remaining rows isolate individual components.",
        format_table(
            ["A", "P", "G", "Correct /247", "Gained vs 0.5", "Lost vs 0.5", "Eligible"],
            [
                [
                    v["attention"],
                    v["prediction"],
                    v["message"],
                    v["correct"],
                    v["gained"],
                    v["lost"],
                    "Yes" if v["eligible"] else "Diagnostic",
                ]
                for v in b["validation"]
            ],
        ),
        f"The best common setting was {selected['scalar']}. The selected fully active setting was {selected['active']}. We froze both before scoring the second 384. Identical configurations appear once.",
        scores(b),
        "The comparison against the previously locked 0.5 on the second panel had "
        + delta(b, selected["active"], EQUAL)
        + ".",
        "Each interval resamples matched questions 100,000 times. It measures question variation for one trained checkpoint. The result is specific to this question format, model, and set of tried gains. A choice of gains outside the common scalar path is experimental.",
        "Reproduce the [search and frozen split](joint2_gain_study.py), [analysis](report_joint2_gains.py) or [first comparison](JOINT2-CONTENT-DETAILS.md).",
    ]
    text = "\n\n".join(txt) + "\n"
    save_json("gains-primary.json", a)
    save_json("gains-secondary.json", b)
    save_csv("gains-validation.csv", b["validation"])
    save_csv(
        "gains-results.csv",
        [
            {"panel": i, "name": k, **v}
            for i, data in enumerate((a, b), 1)
            for k, v in data["scores"].items()
        ],
    )
    save(ARCHIVE / "JOINT2-GAINS.md", text)
    save(Path(__file__).with_name("JOINT2-GAINS.md"), text)
    print("Verified two gain studies", selected)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--first", action="store_true")
    if args.parse_args().first:
        out = first()
        save_json("gains-primary.json", out)
        print("Verified first gain study", out["paired"][EQUAL][UNIT])
    else:
        render()
