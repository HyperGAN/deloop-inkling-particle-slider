"""Pair answers by ID and recompute the scale-up comparison without model calls."""

import csv
import json
import math
from io import StringIO
from pathlib import Path
from statistics import fmean, median

from report_joint2_content import (
    ARM,
    ORIGINAL,
    ROOTS,
    RUNS,
    paired_interval,
    performance,
    read,
    require,
    save,
    sha,
)
from report_joint2_content import format_table as table

ROOT = RUNS / "inkling-joint2-v21-data1792-1792"
ARM_DIR = ROOT / ARM
OUT = ROOT / "arc"
OUTPUT = ROOT / "report"
NAMES = {"control": "896 × 896", "larger": "1,792 × 896", "longer": "1,792 × 1,792"}
DESCRIPTIONS = {"t1": "Plain T1", "t2": "Native T2", "t3": "Teacher T3"}
SIZES = {"validation": 247, "fresh": 174, "known": 768, "historical": 192}


def csvfile(name, rows):
    stream = StringIO()
    write = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    write.writeheader()
    write.writerows(rows)
    save(OUTPUT / (name + ".csv"), stream.getvalue())


def label(model, a):
    return f"{model}-{a:g}" if a else "t1"


def readout():
    lock = read(OUT / "decision.json")
    plan = read(ROOT / "plan.json")
    grid = plan["alpha"]["grid"]
    choices = lock["winners"]
    require(
        lock["selection_protocol"] == sha(ROOT / "plan.json")
        and lock["validation_outcomes"] == sha(OUT / "validation/outcomes.json")
        and lock["raw"]
        == {
            "control": sha(ROOTS["data896"] / ARM / "RAW-896.pt"),
            "larger": sha(ARM_DIR / "RAW-896.pt"),
            "longer": sha(ARM_DIR / "RAW-1792.pt"),
        }
        and len(grid) == len(set(grid)) == 18
        and lock["reference"] == 0.5
        and plan["alpha"]["fresh"] == sha(ROOT / "data/final174.json"),
        "unlocked scores",
    )
    groups = {}
    all_ids = set()
    for split, n in SIZES.items():
        folder = OUT / split
        contract = read(folder / "plan.json")
        require(
            contract["raw"] == lock["raw"]
            and contract["size"] == n
            and contract["batch_size"] == 1
            and contract["selection"]
            == (None if split == "validation" else sha(OUT / "decision.json")),
            "mismatched scorer",
        )
        recorded = read(folder / "outcomes.json")
        ids = [(x["id"], x["gold"]) for x in recorded["t1"]["items"]]
        require(
            len(ids) == len({i for i, _ in ids}) == n
            and not all_ids.intersection(i for i, _ in ids),
            "reused evaluation questions",
        )
        all_ids.update(i for i, _ in ids)
        require(set(recorded) == set(contract["points"]), "incomplete evaluations")
        groups[split] = {}
        for key, obj in recorded.items():
            items = obj["items"]
            require(
                [(x["id"], x["gold"]) for x in items] == ids
                and all(
                    x["choice"] == "ABCD"[x["logits"].index(max(x["logits"]))]
                    and len(x["logits"]) == 4
                    and all(math.isfinite(v) for v in x["logits"])
                    for x in items
                )
                and len(items) == obj["total"] == n
                and sum(x["choice"] == x["gold"] for x in items) == obj["correct"]
                and obj == read(folder / key / "answer.json"),
                "changed answers",
            )
            groups[split][key] = items
    for name in NAMES:
        counts = {
            a: sum(
                x["choice"] == x["gold"] for x in groups["validation"][label(name, a)]
            )
            for a in grid
        }
        require(
            choices[name] == max(grid, key=counts.get)
            and {f"{a:g}": v for a, v in counts.items()} == lock["scores"][name],
            "selection mismatch",
        )
    for i in range(2):
        groups[f"known{i + 1}"] = {
            k: v[i * 384 : (i + 1) * 384] for k, v in groups["known"].items()
        }
    for group, left, right in (
        ("development", "historical", "validation"),
        ("all_test_panels", "known", "fresh"),
    ):
        groups[group] = {k: v + groups[right][k] for k, v in groups[left].items()}
    return groups, choices, grid


def contrasts(w):
    result = {"latest_vs_locked": (label("longer", w["longer"]), label("control", 0.5))}
    for kind, strengths in (
        ("half", dict.fromkeys(NAMES, 0.5)),
        ("unit", dict.fromkeys(NAMES, 1.0)),
        ("calibrated", w),
    ):
        previous, mid, end = [label(n, strengths[n]) for n in NAMES]
        result.update(
            {
                f"pool_{kind}": (mid, previous),
                f"time_{kind}": (end, mid),
                f"both_{kind}": (end, previous),
            }
        )
    return result


def compare(groups, choices):
    summary = {}
    pairs = {}
    for panel, values in groups.items():
        summary[panel] = {}
        for k, answers in values.items():
            stats = performance(answers, values["t3"])
            wrong99 = sum(
                x["choice"] != x["gold"]
                and 1 / sum(math.exp(a - max(x["logits"])) for a in x["logits"]) >= 0.99
                for x in answers
            )
            summary[panel][k] = {**stats, "wrong99": wrong99}
        pairs[panel] = {
            k: {"candidate": a, "reference": b, **paired_interval(values[a], values[b])}
            for k, (a, b) in contrasts(choices).items()
        }
    return summary, pairs


def diagnostic():
    sets = {
        "Run 1 exit": read(ORIGINAL / "heldout/exit.json"),
        "896 × 896": read(ROOTS["data896"] / "heldout/data896.json"),
        "1,792 × 896": read(ROOT / "heldout/native-896.json"),
        "1,792 × 1,792": read(ROOT / "heldout/native-1792.json"),
    }
    allrows = []
    for name, rows in sets.items():
        require(
            [x["strength"] for x in rows] == [0.0, 0.25, 0.5, 0.75, 1.0]
            and rows[0] == sets["Run 1 exit"][0],
            "diagnostic controls changed",
        )
        for x in rows:
            allrows.append(
                {
                    "arm": name,
                    **{k: v for k, v in x.items() if k != "layer_exit_mse"},
                    **{f"mse_{k}": x["layer_exit_mse"][str(k)] for k in range(6, 18)},
                }
            )
    csvfile("diagnostics", allrows)
    frames = []
    for i in range(1, 1793):
        f = read(ARM_DIR / f"frames/{i}.json")
        require(
            f["step"] == i
            and f["g_loss"] == f["optimizer_stats"]["g_loss"]
            and f["prompts"] == 16,
            "wrong measurement",
        )
        m = f["metrics"]
        frames.append(
            {
                "step": i,
                "g_loss": f["g_loss"],
                "mean_band_mse": m["mean_band_mse"],
                "logit_kl": m["kl_to_teacher"],
                "diagnostic_batch": m.get("diagnostic_batch_size", 1),
                "update_seconds": f["update_seconds"],
                "readout_seconds": f["readout_seconds"],
                **{f"mse_{k}": m["layer_exit_mse"][str(k)] for k in range(6, 18)},
            }
        )
    csvfile("frames", frames)
    windows = []
    for t in range(224, 1793, 224):
        span = frames[t - 224 : t]
        windows.append(
            [
                f"{t - 223}–{t}",
                *[
                    f"{fmean(x[k] for x in span):.4f}"
                    for k in ("g_loss", "mean_band_mse", "logit_kl")
                ],
                f"{median(x['update_seconds'] for x in span):.2f}",
            ]
        )
    title = [
        "### Training diagnostics",
        "Every update includes G loss and a 16-prompt observation. The windows below use strength one. Ordinary observations are right-padded batches of 16, while every saved RAW uses the serial path. ARC always uses serial forwards. These quantities do not enter the selection rule.",
        table(
            [
                "Updates",
                "Mean G loss",
                "Mean band MSE",
                "Mean logit KL",
                "Median optimizer step, s",
            ],
            windows,
        ),
        "### Original 16 prompts",
        "Each entry lists KL to the teacher, layer-17 MSE, layer-17 cosine and all-token argmax agreement, in that order. All four systems were measured under the same pinned stack. The earlier historical run used a different runtime.",
        table(
            ["Alpha", *sets],
            [
                [
                    x["strength"],
                    *[
                        f"{s[i]['kl_to_teacher']:.4f} / {s[i]['band_exit_mse']:.2f} / {s[i]['band_exit_cosine']:.3f} / {s[i]['argmax_agreement']:.3f}"
                        for s in sets.values()
                    ],
                ]
                for i, x in enumerate(sets["Run 1 exit"])
            ],
        ),
    ]
    locked = read(ROOT / "heldout/locked.json")
    require(locked["decision"] == sha(OUT / "decision.json"), "different replay")
    title.append(
        table(
            [
                "Validation-selected replay",
                "Alpha",
                "Logit KL",
                "Mean band MSE",
                "Exit MSE",
                "Exit cosine",
                "Argmax",
            ],
            [
                [
                    NAMES[k],
                    row["strength"],
                    *[
                        f"{row[m]:.4f}"
                        for m in (
                            "kl_to_teacher",
                            "mean_band_mse",
                            "band_exit_mse",
                            "band_exit_cosine",
                            "argmax_agreement",
                        )
                    ],
                ]
                for k, row in locked["values"].items()
            ],
        )
    )
    title.append(
        table(
            ["Layer at alpha 1", *sets],
            [
                [i, *[f"{s[-1]['layer_exit_mse'][str(i)]:.4f}" for s in sets.values()]]
                for i in range(6, 18)
            ],
        )
    )
    return title


def generations():
    generation = read(ROOT / "heldout/generation-plan.json")
    require(
        generation["reply_step"] == 1600
        and generation["raw"]["1600"] == sha(ARM_DIR / "RAW-1600.pt"),
        "invalid generation checkpoint",
    )
    sections = [
        "### The three original completion prompts",
        "We used greedy decoding for up to 32 new tokens. The latest eligible generation checkpoint was step 1,600 at strength one. The two native controls are archived completions from the same reconstruction. No replies selected the model or caused a stop.",
    ]
    data = {
        "Plain T1": read(ORIGINAL / "heldout/generation-plain.json"),
        "One pass with the slider": read(ROOT / "heldout/generation-longer.json"),
        "Teacher T3": read(ORIGINAL / "heldout/generation-teacher.json"),
    }
    for i, p in enumerate(generation["prompts"]):
        sections.append(f"#### Prompt {i + 1}")
        for tag, items in data.items():
            row = items[i]
            require(
                row["prompt"] == p and row["text"].startswith(p), "wrong completion"
            )
            sections.append(tag + "\n\n```text\n" + row["text"] + "\n```")
    return sections


def result_text(delta):
    return f"{delta['net']:+d} ({delta['pp']:+.2f} pp, 95% interval {delta['lo']:+.2f} to {delta['hi']:+.2f})"


def persistent_errors(values):
    results = {
        "all_wrong": 0,
        "same_wrong": 0,
        "teacher_recovers": 0,
        "teacher_correct_both_ends_wrong": 0,
    }
    for first, middle, last, teacher in zip(
        *(values[label(k, 0.5)] for k in NAMES), values["t3"], strict=True
    ):
        rows = (first, middle, last, teacher)
        require(
            len({(q["id"], q["gold"]) for q in rows}) == 1,
            "different diagnostic questions",
        )
        gold = teacher["gold"]
        correct = teacher["choice"] == gold
        if correct and first["choice"] != gold and last["choice"] != gold:
            results["teacher_correct_both_ends_wrong"] += 1
        if all(q["choice"] != gold for q in rows[:3]):
            results["all_wrong"] += 1
            results["same_wrong"] += len({q["choice"] for q in rows[:3]}) == 1
            results["teacher_recovers"] += correct
    return results


def render():
    groups, winners, grid = readout()
    stats, pairs = compare(groups, winners)
    errors = {
        k: persistent_errors(groups[k]) for k in ("fresh", "known", "all_test_panels")
    }
    pooled = stats["all_test_panels"]
    repeated = errors["all_test_panels"]
    half = [pooled[label(k, 0.5)]["correct"] for k in NAMES]
    fixed = pairs["all_test_panels"]["both_half"]
    require(
        half == [762, 754, 765]
        and fixed["lo"] < 0 < fixed["hi"]
        and pairs["fresh"]["latest_vs_locked"]["net"] == -1,
        "review interpretation against changed results",
    )
    csvfile(
        "accuracy",
        [
            {"panel": p, "point": k, **v}
            for p, arm in stats.items()
            for k, v in arm.items()
        ],
    )
    csvfile(
        "paired",
        [
            {"panel": p, "comparison": k, **v}
            for p, arm in pairs.items()
            for k, v in arm.items()
        ],
    )
    save(
        OUTPUT / "summary.json",
        json.dumps(
            {
                "validation_winners": winners,
                "scores": stats,
                "paired": pairs,
                "common_errors_at_half": errors,
            },
            allow_nan=False,
            indent=2,
        )
        + "\n",
    )
    primary = pairs["fresh"]["latest_vs_locked"]
    base = stats["fresh"][primary["reference"]]
    latest = stats["fresh"][primary["candidate"]]
    ref = stats["fresh"]["t3"]
    panels = {
        "validation": "Val /247",
        "development": "Dev /439",
        "known1": "Prior A /384",
        "known2": "Prior B /384",
        "known": "Prior /768",
        "fresh": "Fresh /174",
        "all_test_panels": "Pooled /942",
    }
    rows = [
        [title, *[stats[p][k]["correct"] for p in panels]]
        for k, title in DESCRIPTIONS.items()
    ]
    for model, name in NAMES.items():
        for a in dict.fromkeys((0.5, 1.0, winners[model])):
            rows.append(
                [
                    f"{name} at {a:g}" + (" (selected)" if a == winners[model] else ""),
                    *[stats[p][label(model, a)]["correct"] for p in panels],
                ]
            )
    interval = (
        "The paired interval includes zero."
        if primary["lo"] <= 0 <= primary["hi"]
        else "The paired interval excludes zero."
    )
    txt = [
        "# Does doubling data and training help this one-pass model?",
        "**Doubling the training pool and updates did not produce a clear win.** Both one-pass sliders scored about 81% at half strength. The three-pass teacher scored 95%. The time between the first and last recorded updates fell from 4 h 36 min for 896 updates to 3 h 36 min for 1,792. [Execution changes](JOINT2-SHORTCUTS.md) and shared GPU load both affect these timings. They exclude data preparation and ARC scoring.",
        "### The primary test",
        f"The latest checkpoint at alpha {winners['longer']:g} got **{latest['correct']}/174** on the untouched ARC-Challenge panel. The previous reference at 0.5 got **{base['correct']}/174**. The new model gained {primary['gained']} and lost {primary['lost']}. The paired change was {primary['pp']:+.2f} percentage points (95% interval {primary['lo']:+.2f} to {primary['hi']:+.2f}). {interval} The three-pass teacher got {ref['correct']}/174.",
        "### What training longer changed",
        f"At the same half strength on the 942 combined test questions, the original run answered {half[0]} correctly. The larger pool answered {half[1]} at the same update count and {half[2]} after twice as many updates. The extra visit gained {half[2] - half[1]} answers overall. That left the longer run {fixed['net']} above the old run ({fixed['pp']:+.2f} percentage points, paired 95% interval {fixed['lo']:+.2f} to {fixed['hi']:+.2f}). It gained {fixed['gained']} and lost {fixed['lost']} relative to the original.",
        "On the fresh 174 questions alone, the longer checkpoint scored 147 at half strength versus 141 for the old one. On the earlier 768 the result was 618 versus 621. We kept the choice made on validation and reported this fixed-strength comparison separately.",
        "### What kept going wrong",
        f"At half strength, all three checkpoints missed {repeated['all_wrong']} of the same 942 questions. They picked exactly the same wrong answer on {repeated['same_wrong']} of them. The teacher could answer {repeated['teacher_recovers']} of those {repeated['all_wrong']} shared misses. This tells us many errors persist across more data and steps. It does not establish why.",
        "[The precommitted comparison](JOINT2-SCALE.md) uses one seed. The midpoint changes training diversity, visit count and source difficulty at the same update count. The second half adds a balanced visit on the same questions, including two new prefix positions per question. Neither comparison can establish a general limit on one-pass reasoning.",
        "## Correct answers",
        "Rows identify training questions × updates. Development includes validation. The pooled 942 combine both previous panels with the fresh 174. Only the last 174 were previously untouched. Treat the pooled comparisons as descriptive.",
        table(["System", *panels.values()], rows),
        "## Separating the changes",
        "Each cell shows the change in correct answers, the percentage-point change and its paired 95% bootstrap interval. The latest-versus-locked row on the fresh panel is the primary comparison. All other comparisons are descriptive. We did not retune on the results.",
        table(
            ["Comparison", "Fresh /174", "Prior /768", "Pooled /942"],
            [
                [
                    title,
                    *[
                        result_text(pairs[p][k])
                        for p in ("fresh", "known", "all_test_panels")
                    ],
                ]
                for k, title in [
                    ("latest_vs_locked", "Latest vs old at 0.5"),
                    ("pool_half", "More questions at 0.5"),
                    ("time_half", "More updates at 0.5"),
                    ("both_half", "Both at 0.5"),
                    ("pool_unit", "More questions at 1"),
                    ("time_unit", "More updates at 1"),
                    ("both_unit", "Both at 1"),
                    ("pool_calibrated", "More questions, selected alpha"),
                    ("time_calibrated", "More updates, selected alpha"),
                    ("both_calibrated", "Both, selected alpha"),
                ]
            ],
        ),
        "## The alpha search",
        "All strengths were evaluated on the same 247 validation questions. An asterisk marks the choice for each RAW. Archived answers were reused after checking scalar settings and reproducing the recorded logits. Each new answer used a serial forward. Above one, the evaluation wrapper applies the same multiplier to all branches and controller gains without changing the checkpoint.",
        table(
            ["Alpha", *NAMES.values()],
            [
                [
                    f"{a:g}",
                    *[
                        str(stats["validation"][label(n, a)]["correct"])
                        + ("*" if winners[n] == a else "")
                        for n in NAMES
                    ],
                ]
                for a in sorted(grid)
            ],
        ),
        "## Where the teacher still wins",
        "These are counts on the fresh 174. Confident errors mean a wrong A–D choice with at least 99% of the probability among those four choices. The confidence measure does not include the rest of the vocabulary.",
        table(
            [
                "Student",
                "Matches T3",
                "Teacher only correct",
                "Student only correct",
                "Confident errors",
            ],
            [
                [
                    NAMES[m] + f" at {a:g}",
                    *[
                        stats["fresh"][label(m, a)][k]
                        for k in (
                            "teacher_agreement",
                            "teacher_only",
                            "student_only",
                            "wrong99",
                        )
                    ],
                ]
                for m, a in dict.fromkeys([("control", 0.5), *winners.items()])
            ],
        ),
        "## Checks",
        *diagnostic(),
        *generations(),
    ]
    report = "\n\n".join(txt) + "\n"
    save(OUTPUT / "JOINT2-SCALE-RESULTS.md", report)
    save(Path(__file__).with_name("JOINT2-SCALE-RESULTS.md"), report)
    print(txt[1])


if __name__ == "__main__":
    render()
