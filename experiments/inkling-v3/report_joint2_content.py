"""Recompute tables from the frozen per-question and per-update evidence. No model calls."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np
from experiment_paths import RUNS

FOLDERS = {
    "fixed": "896",
    "rotated": "rotate-896",
    "content": "content4-896",
    "wide": "content4-wide-896",
    "data896": "data896-896",
    "mixed": "content3last-896",
    "combined": "content3last-data896-896",
    "history": "history11-data896-896",
}
LABELS = {
    "t1": "Native T1",
    "t2": "Native T2",
    "t3": "Native T3",
    "exit-1": "Exit at 1.0",
    "exit-0.5": "Exit at 0.5",
    "fixed": "Fixed 448",
    "rotated": "Rotation 448",
    "content": "Content 448",
    "wide": "Content 448, wide",
    "data896": "Rotation 896",
    "mixed": "Mixed 448",
    "combined": "Mixed 896",
    "history": "Two memories 896",
    "scalar": "Calibrated",
}
ROOTS = {k: RUNS / ("inkling-joint2-v21-" + s) for k, s in FOLDERS.items()}
ORIGINAL = ROOTS["rotated"]
C4 = ROOTS["content"]
CONFIRM = C4 / "confirmation"
ALPHA = C4 / "scalar-strength"
OUT = C4.with_name("inkling-joint2-v21-content-comparison")
ARCHIVE = OUT / "tables"
ARM = "anima-joint2"
TICKS = (112, 200, 400, 448, 600, 800, 896)
NATIVE = ["t1", "t2", "t3"]
STRENGTHS = [0.0, 0.25, 0.5, 0.75, 1.0]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(path, text):
    if path.exists():
        require(path.read_bytes() == text.encode(), f"refusing to replace {path}")
        return
    with path.open("x") as f:
        f.write(text)


def save_csv(name, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    save(ARCHIVE / name, buffer.getvalue())


def paired_interval(a, b):
    """Question-level paired 95% percentile interval and exact two-sided McNemar test."""
    gains = losses = 0
    for x, y in zip(a, b, strict=True):
        require((x["id"], x["gold"]) == (y["id"], y["gold"]), "mismatched pairs")
        diff = (x["choice"] == x["gold"]) - (y["choice"] == y["gold"])
        gains += diff == 1
        losses += diff == -1
    n = len(a)
    require(n > 0 and len({x["id"] for x in a}) == n, "empty or repeated pairs")
    cnt = gains + losses
    p = min(
        1.0, 2 * sum(math.comb(cnt, i) for i in range(min(gains, losses) + 1)) / 2**cnt
    )
    # A paired bootstrap resamples the 3-valued difference, {+1,-1,0}.
    draws = np.random.default_rng(18).multinomial(
        n, [gains / n, losses / n, (n - cnt) / n], 100000
    )
    low, high = np.quantile((draws[:, 0] - draws[:, 1]) * 100 / n, [0.025, 0.975])
    return {
        "n": n,
        "gained": gains,
        "lost": losses,
        "net": gains - losses,
        "pp": 100 * (gains - losses) / n,
        "lo": float(low),
        "hi": float(high),
        "p": p,
    }


def interaction(arms):
    """Paired difference in the effect of the larger data pool across two slot policies."""
    values = []
    for quad in zip(
        *(arms[k] for k in ("combined", "mixed", "data896", "rotated")), strict=True
    ):
        require(
            len({(row["id"], row["gold"]) for row in quad}) == 1,
            "misaligned factorial comparison",
        )
        a, b, c, d = [int(row["choice"] == row["gold"]) for row in quad]
        values.append(a - b - c + d)
    n = len(values)
    weights = np.arange(-2, 3)
    probabilities = [values.count(k) / n for k in weights]
    samples = np.random.default_rng(18).multinomial(n, probabilities, 100000)
    lo, hi = np.quantile((samples @ weights) * 100 / n, [0.025, 0.975])
    return {
        "n": n,
        "net": sum(values),
        "pp": 100 * sum(values) / n,
        "lo": float(lo),
        "hi": float(hi),
    }


def format_table(head, rows):
    def line(values):
        require(len(head) == len(values), "different table widths")
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join(
        [
            line(head),
            line(["---"] + ["---:"] * (len(head) - 1)),
            *(line(row) for row in rows),
        ]
    )


def verify_model(k, root, digest):
    folder = root / ARM
    require(sha(folder / "RAW-896.pt") == digest, f"unmatched model {k}")
    if k in ("fixed", "rotated"):
        return
    graph = read(root / "proof/graph-896.json")["verified"]
    replay = read(root / "native-replay/checks.json")
    restored = read(root / "proof/restore.json")
    verified = read(folder / "verification-896.json")
    trace = read(root / "proof/trace-896.json")
    require(
        graph["generator_losses"] == 896
        and graph["layer_mses"] == 12 * 897
        and graph["disk_roundtrip_exact"]
        and replay["native_probes"] == list(TICKS)
        and replay["exact_zero"]
        and replay["raw"]["896"] == digest == trace["raw_sha256"]
        and restored["optimizer_updates"] == replay["updates"] == 0
        and set(TICKS) <= {x["step"] for x in restored["restores"]}
        and verified["changed_branches"] == 25
        and all(
            verified[x]
            for x in ("base_frozen", "exact_zero", "bank_changed", "critic_changed")
        ),
        f"incomplete proof for {k}",
    )


def evidence(split, key):
    if split == "confirmation":
        parent = OUT / "exit-comparison" if key.startswith("exit-") else CONFIRM
        packet = read(parent / f"{key}-{split}.json")
    else:
        root = ORIGINAL if key in (*NATIVE, "fixed", "rotated") else ROOTS[key]
        kind = "transfer" if root == ORIGINAL and split == "validation" else "arc"
        packet = read(root / kind / f"{key}-{split}.json")
    if key in ROOTS:
        require(
            packet["config"]["checkpoint_sha256"]
            == sha(ROOTS[key] / ARM / "RAW-896.pt")
            and packet["config"]["strength"] == 1.0,
            "wrong checkpoint or strength",
        )
    result = packet["outcome"]
    items = result["items"]
    require(
        len(items) == result["total"]
        and sum(item["choice"] == item["gold"] for item in items) == result["correct"],
        "wrong counts",
    )
    return items


def performance(items, teacher):
    require(
        [(x["id"], x["gold"]) for x in items]
        == [(x["id"], x["gold"]) for x in teacher],
        "teacher question mismatch",
    )
    correct = matches = teacher_wins = student_wins = 0
    mistakes = []
    for row, t in zip(items, teacher, strict=True):
        ok = row["choice"] == row["gold"]
        ref = t["choice"] == t["gold"]
        correct += ok
        matches += row["choice"] == t["choice"]
        teacher_wins += ref and not ok
        student_wins += ok and not ref
        if not ok:
            scores = row["logits"]
            mistakes.append(1 / sum(math.exp(v - max(scores)) for v in scores))
    return {
        "n": len(items),
        "correct": correct,
        "percentage": 100 * correct / len(items),
        "teacher_agreement": matches,
        "teacher_only": teacher_wins,
        "student_only": student_wins,
        "wrong_confidence": fmean(mistakes) if mistakes else None,
    }


def accuracy(names):
    old = (*NATIVE, *names)
    current = (*NATIVE, "exit-1", "exit-0.5", *names)
    splits = {
        s: {k: evidence(s, k) for k in old}
        for s in ("separate96", "audit96", "validation")
    }
    splits["development"] = {
        k: [item for d in splits.values() for item in d[k]] for k in old
    }
    splits["confirmation"] = {k: evidence("confirmation", k) for k in current}
    metrics = {
        s: {k: performance(items, batch["t3"]) for k, items in batch.items()}
        for s, batch in splits.items()
    }
    pairs = {}
    interactions = {}
    for s in ("development", "confirmation"):
        batch = splits[s]
        pairs[s] = {
            k: {b: paired_interval(a, c) for b, c in batch.items() if b != k}
            for k, a in batch.items()
            if k in names
        }
        if "combined" in batch:
            interactions[s] = interaction(batch)
    checked = read(OUT / "exit-comparison/scores.json")
    for k, row in metrics["confirmation"].items():
        require(
            row["n"] == 384
            and all(row[m] == checked[k][m] for m in ("correct", "teacher_agreement")),
            "disagrees with confirmation report",
        )
    require(
        all(row["n"] == 439 for row in metrics["development"].values()),
        "wrong development set",
    )
    return metrics, pairs, interactions


def diagnostics(names):
    sweep = {}
    layers = []
    old = read(ORIGINAL / "heldout/plan.json")
    legacy = old["original_reported_run1"]
    for name in ("exit", *names):
        parent = ORIGINAL if name in ("exit", "fixed", "rotated") else ROOTS[name]
        data = read(parent / f"heldout/{name}.json")
        require(
            [d["strength"] for d in data] == STRENGTHS
            and (not sweep or data[0] == sweep["exit"][0]),
            "diagnostic bypass disagreement",
        )
        sweep[name] = data
        for d in data:
            require(
                set(d["layer_exit_mse"]) == {str(i) for i in range(6, 18)},
                "expected 12 exits",
            )
            layers.append(
                {
                    "arm": name,
                    **{k: v for k, v in d.items() if k != "layer_exit_mse"},
                    **{"mse_" + k: v for k, v in d["layer_exit_mse"].items()},
                }
            )
    traces = []
    for k in names:
        for end in (224, 448, 672, 896):
            frames = [
                read(ROOTS[k] / ARM / f"frames/{t}.json")
                for t in range(end - 223, end + 1)
            ]
            require(
                [p["step"] for p in frames] == list(range(end - 223, end + 1)),
                "missing or duplicated updates",
            )
            traces.append(
                {
                    "arm": k,
                    "end": end,
                    "g_loss": fmean(x["g_loss"] for x in frames),
                    **{
                        m: fmean(x["metrics"][m] for x in frames)
                        for m in ("mean_band_mse", "kl_to_teacher", "argmax_agreement")
                    },
                }
            )
    return sweep, legacy, layers, traces


def generations(names):
    path = ORIGINAL / "heldout/generation-plan.json"
    require(read(path)["step"] == 800, "wrong generation checkpoint")
    responses = {}
    for label in ("plain", *names, "teacher"):
        p = (
            ORIGINAL
            if label in ("plain", "teacher", "fixed", "rotated")
            else ROOTS[label]
        )
        if p != ORIGINAL:
            generation = read(p / "heldout/plan.json")
            require(
                generation["reply_step"] == 800
                and generation["generation_checkpoint"] == sha(p / ARM / "RAW-800.pt"),
                "wrong reply checkpoint",
            )
        answers = read(p / f"heldout/generation-{label}.json")
        require(
            len(answers) == 3
            and all(row["text"].startswith(row["prompt"]) for row in answers),
            "incomplete generation",
        )
        responses[label] = answers
    text = [
        "## Verbatim generation observations",
        "The three original prompts use greedy decoding up to 32 new tokens. Each block includes the prompt. The native controls use the frozen master. The trained adapters use RAW 800 at strength one, the last scheduled text checkpoint. The primary numerical comparison uses RAW 896. We made no selection from this text.",
    ]
    for i, row in enumerate(responses["plain"]):
        text.append(f"### Prompt {i + 1} · " + row["prompt"])
        for label, rows in responses.items():
            require(rows[i]["prompt"] == row["prompt"], "reply prompt changed")
            name = {"plain": "Native T1", "teacher": "Native T3"}.get(
                label, LABELS.get(label)
            )
            text.append(f"**{name}**\n\n~~~text\n{rows[i]['text']}\n~~~")
    return "\n\n".join(text)


def render():
    plan = read(CONFIRM / "frozen.json")
    models = plan["checkpoints"]
    frozen = read(ALPHA / "frozen.json")
    leader = frozen["model"]
    require(
        models == read(ALPHA / "plan.json")["terminal_raws"]
        and models[leader] == frozen["raw"]
        and plan["panel"] == sha(CONFIRM / "panel.json"),
        "different model list",
    )
    for name, h in models.items():
        verify_model(name, ROOTS[name], h)
    stats, pairs, cross = accuracy(models)
    dev, test = stats["development"], stats["confirmation"]
    require(
        leader == max(models, key=lambda n: dev[n]["correct"]),
        "selection disagrees with development score",
    )
    sweeps, legacy, layers, windows = diagnostics(models)
    names = {**LABELS, "exit": "Run 1 replay"}
    text = [
        "# Inkling Joint2 evidence tables",
        "The [main report](JOINT2-CONTENT.md) gives the verdict and experiment design. These tables come from the saved question records, native replay sweeps and optimizer frames. All new training used frozen Inkling v3 with ParticleGAN 0.19.0 and Unified v21. Only the last RAW at the declared budget entered the accuracy comparison.",
    ]
    text.extend(
        [
            "## Accuracy and agreement",
            "The two development panels of 96 items and the validation panel of 247 items were already used during exploration. The 384 confirmation questions were held aside. Each question counts once. T3 agreement counts the same letter, including shared mistakes. The last two columns count questions only one model got right.",
        ]
    )
    rows = []
    for k, x in test.items():
        prior = [
            stats[s][k]["correct"] if k in stats[s] else "—"
            for s in ("separate96", "audit96", "validation", "development")
        ]
        rows.append(
            [
                names[k],
                *prior,
                x["correct"],
                f"{x['percentage']:.2f}%",
                x["teacher_agreement"],
                x["student_only"],
                x["teacher_only"],
            ]
        )
    text.append(
        format_table(
            [
                "Configuration",
                "A /96",
                "B /96",
                "Val /247",
                "Dev /439",
                "New /384",
                "New accuracy",
                "Agrees with T3",
                "Only this model",
                "Only T3",
            ],
            rows,
        )
    )
    text.append("## Paired results on the 384 new questions")
    text.append(
        "The interval resamples matched questions 100,000 times with seed 18. The p values use an exact two-sided test on the discordant pairs, without multiplicity adjustment. They describe sampling variation across items for these particular runs. They cannot estimate variation across training seeds."
    )
    comparisons = list(
        dict.fromkeys(
            [
                (leader, r)
                for r in ("t1", "t2", "t3", "exit-1", "exit-0.5", "fixed", "rotated")
                if leader != r
            ]
            + [
                ("rotated", "fixed"),
                ("content", "rotated"),
                ("wide", "content"),
                ("mixed", "content"),
                ("mixed", "rotated"),
                ("data896", "rotated"),
                ("combined", "mixed"),
                ("combined", "data896"),
                ("history", "data896"),
            ]
        )
    )
    rows = []
    for a, b in comparisons:
        if a not in test or b not in test:
            continue
        result = pairs["confirmation"][a][b]
        rows.append(
            [
                names[a],
                names[b],
                result["gained"],
                result["lost"],
                f"{result['pp']:+.2f}",
                f"{result['lo']:+.2f} to {result['hi']:+.2f}",
                f"{result['p']:.3g}",
            ]
        )
    text.append(
        format_table(
            [
                "Model",
                "Reference",
                "Gained",
                "Lost",
                "Change in points",
                "95% interval",
                "Paired p",
            ],
            rows,
        )
    )
    if "confirmation" in cross:
        diff = cross["confirmation"]
        text.append(
            f"Doubling the pool changed the mixed recipe’s accuracy by {diff['pp']:+.2f} percentage points more than it changed rotation’s accuracy, with a paired 95% interval from {diff['lo']:+.2f} to {diff['hi']:+.2f} points. The mixed recipe changes both the type of earlier positions and the number of decision slots."
        )
    text.append("## The same 16 prompts at five strengths")
    text.append(
        f"Each cell shows full-vocabulary KL to T3, layer 17 exit MSE, layer 17 cosine, and top-token agreement in percent, in that order. Run 1 was replayed in the current runtime. The first column of metrics preserves the original run log. All strength-zero rows of the replayed models are identical. The preselected student is {names[leader]}."
    )

    def cell(x):
        return f"{x['kl_to_teacher']:.4f} / {x['band_exit_mse']:.3f} / {x['band_exit_cosine']:.4f} / {100 * x['argmax_agreement']:.2f}"

    text.append(
        format_table(
            ["Strength", "Run 1 as logged", "Run 1 replay", names[leader]],
            [
                [a, cell(legacy[j]), cell(sweeps["exit"][j]), cell(sweeps[leader][j])]
                for j, a in enumerate(STRENGTHS)
            ],
        )
    )
    for k, items in sweeps.items():
        if k in ("exit", leader):
            continue
        text.append(f"### {names[k]}")
        text.append(
            format_table(
                ["Strength", "KL", "Exit MSE", "Exit cosine", "Top-token agreement"],
                [
                    [
                        d["strength"],
                        f"{d['kl_to_teacher']:.4f}",
                        f"{d['band_exit_mse']:.3f}",
                        f"{d['band_exit_cosine']:.4f}",
                        f"{100 * d['argmax_agreement']:.2f}%",
                    ]
                    for d in items
                ],
            )
        )
    text.append("## Layer exit MSE at strength one")
    text.append(
        "Each value compares that student block’s exit with the same block on the teacher’s final pass. Plain T1 is measured at strength zero. The CSV retains every strength and layer."
    )
    text.append(
        format_table(
            ["Block", "Plain T1", *(names[k] for k in sweeps)],
            [
                [
                    layer,
                    f"{sweeps['exit'][0]['layer_exit_mse'][str(layer)]:.4f}",
                    *(
                        f"{rows[-1]['layer_exit_mse'][str(layer)]:.4f}"
                        for rows in sweeps.values()
                    ),
                ]
                for layer in range(6, 18)
            ],
        )
    )
    text.append("## Training curves")
    text.append(
        "Each number is a mean over 224 consecutive updates. Every optimizer update has a logged generator loss, KL and MSE. The diagnostics use the 16 original prompts. No metric in this table selected weights."
    )
    text.append(
        format_table(
            [
                "Model",
                "End step",
                "G loss",
                "Mean block MSE",
                "KL",
                "Top-token agreement",
            ],
            [
                [
                    names[x["arm"]],
                    x["end"],
                    f"{x['g_loss']:.3f}",
                    f"{x['mean_band_mse']:.4f}",
                    f"{x['kl_to_teacher']:.4f}",
                    f"{100 * x['argmax_agreement']:.2f}%",
                ]
                for x in windows
            ],
        )
    )
    text.append("## Checkpoints")
    text.append(
        "The final adapter is stored under each run’s anima-joint2 directory as RAW-896.pt."
    )
    for k, value in models.items():
        text.append(
            f"* {names[k]} ({ROOTS[k].name}) · SHA-256 "
            + chr(96)
            + value
            + chr(96)
        )
    text.append(generations(models))
    full = "\n\n".join(text) + "\n"
    ARCHIVE.mkdir(exist_ok=True)
    save_csv("diagnostic-sweeps.csv", layers)
    save_csv("windows.csv", windows)
    save_csv(
        "scores.csv",
        [
            dict(panel=s, arm=k, **v)
            for s, table in stats.items()
            for k, v in table.items()
        ],
    )
    save_csv(
        "paired.csv",
        [
            dict(panel=s, model=k, reference=b, **r)
            for s, table in pairs.items()
            for k, row in table.items()
            for b, r in row.items()
        ],
    )
    save(
        ARCHIVE / "summary.json",
        json.dumps(
            {
                "selected": leader,
                "counts": stats,
                "paired": pairs,
                "interaction": cross,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
    )
    save(ARCHIVE / "JOINT2-CONTENT-DETAILS.md", full)
    save(Path(__file__).with_name("JOINT2-CONTENT-DETAILS.md"), full)
    print(
        "Verified",
        leader,
        test[leader],
        pairs["confirmation"][leader]["rotated"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    render()
