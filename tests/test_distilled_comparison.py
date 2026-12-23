"""Offline checks for the two independent adapter columns and the PEFT export."""

import csv
import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
MINI = ROOT / "mini"
DIR = MINI / "evaluation/standard_lora"
LABELS = ["Original", "PLoRA", "Distilled LoRA"]
COLUMNS = ["original", "full-plora", "distilled-lora"]
GAINS = [0, 0.5, 1.0]


def load(p):
    return json.loads(p.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(MINI))
    monkeypatch.setitem(
        sys.modules,
        "evaluate_mini",
        SimpleNamespace(ev=SimpleNamespace(check=require, read=load)),
    )
    monkeypatch.delitem(sys.modules, "compare_passes", raising=False)
    try:
        yield import_module("compare_passes")
    finally:
        sys.modules.pop("compare_passes", None)


def test_fixed_scales_and_schedule(bench):
    assert list(bench.COLUMNS) == COLUMNS
    assert list(bench.NAMES) == LABELS
    for d in (1, 2, 3):
        for k, g in zip(COLUMNS, GAINS, strict=True):
            assert bench.setting(k, d) == (f"{k}-{d}", [g] * d)
    assert bench.setting("full-plora", 2, True) == ("full-plora-late", [0, 0.75])
    assert bench.setting("distilled-lora", 2, True) == ("distilled-lora-late", [0, 1.5])
    assert bench.setting("original", 2, True) == ("original-2", [0, 0])
    assert bench.model_name("distilled") == "distilled-lora"
    assert bench.model_name("plora") == "full-plora"
    assert bench.setting("attention-only", 2) == ("attention-only-2", [0.5, 0.5])
    for k in ("distilled", "unknown", "plora"):
        with pytest.raises(ValueError):
            bench.setting(k, 1)
    with pytest.raises(ValueError):
        bench.setting("full-plora", 3, True)


def test_answer_changes_and_transfer(bench):
    names = [bench.setting(m, 1)[0] for m in COLUMNS]
    rows = [
        dict(zip(names, line, strict=True))
        for line in ["BAA", "BAB", "BBA", "ACD", "BBB"]
    ]
    assert bench.paired(rows, "AAAAA", 1) == {
        "source_gain": 1,
        "lora_gain": 1,
        "fixed": 1,
        "lost": 1,
        "agreement": 2,
    }
    for gain in (104, 138, 172):
        assert bench.gain_check({"source_gain": 138, "lora_gain": gain})
    for gain in (-138, 103, 173):
        assert not bench.gain_check({"source_gain": 138, "lora_gain": gain})
    assert not bench.gain_check({"source_gain": 0, "lora_gain": 0})


def test_actual_conversion():
    dist = load(DIR / "distillation.json")
    scores = load(DIR / "scores.json")
    assert (
        dist["source_sha256"]
        == load(MINI / "plora.json")["sha256"]
        == scores["source_sha256"]
    )
    assert dist["files"] == scores["files"]
    assert set(dist["files"]) == {"adapter_model.safetensors", "adapter_config.json"}
    assert dist["files"]["adapter_model.safetensors"] != dist["source_sha256"]
    assert dist["rank"] == dist["rows_per_call"] == 16
    assert dist["ridge_fraction"] == 0.01
    assert dist["projection_count"] == scores["controls"]["hosts"] == 24
    assert scores["controls"]["particle_runtime"] is False
    assert dist["source_strength"] == 0.5 and dist["lora_strength"] == 1.0
    assert len(dist["relative_sse_by_question"]) == len(dist["validation_ids"]) == 32
    ids = DIR / "calibration_ids.json"
    assert len(set(load(ids))) == len(load(ids)) == dist["calibration_questions"] == 896
    assert (
        hashlib.sha256(ids.read_bytes()).hexdigest() == dist["calibration_ids_sha256"]
    )
    assert not set(load(ids)).intersection(dist["validation_ids"])


def table(p, label):
    blocks = [
        s for s in p.read_text().split("\n\n") if s.startswith("| " + label + " |")
    ]
    assert len(blocks) == 1
    return [
        [v.strip() for v in line.strip("|").split("|")]
        for line in blocks[0].splitlines()
    ]


@pytest.mark.parametrize(
    "panel,name,n",
    [
        ("pooled", "ARC-Challenge", 942),
        ("easy", "ARC-Easy", 256),
        ("validation", "Validation", 247),
    ],
)
def test_evidence_and_primary_tables(bench, panel, name, n):
    src = load(DIR / "scores.json")
    doc = src["panels"][panel]
    scores = doc["scores"]
    ids, frozen = bench.archived(panel)
    with (DIR / (panel + ".csv")).open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert ids == [r["id"] for r in rows]
    assert len(rows) == len(set(ids)) == n
    assert not set(ids).intersection(load(DIR / "calibration_ids.json"))
    assert set(scores) == set(dict(bench.conditions(panel))) == set(rows[0]) - {"id"}
    for key, gains in bench.conditions(panel):
        values = [r[key] for r in rows]
        assert all(v in ("A", "B", "C", "D") for v in values)
        assert scores[key]["strengths"] == gains and scores[key]["n"] == n
        if key in frozen:
            assert (values, scores[key]["logits_sha256"]) == frozen[key]
    for d, paired in doc["pairs"].items():
        late = d == "late"
        keys = [bench.setting(m, 2 if late else int(d), late)[0] for m in COLUMNS]
        off, source, student = [scores[k]["correct"] for k in keys]
        assert paired["source_gain"] == source - off
        assert paired["lora_gain"] == student - off
        assert paired["fixed"] - paired["lost"] == student - source
        assert paired["agreement"] == sum(r[keys[1]] == r[keys[2]] for r in rows)
    if panel == "validation":
        assert bench.gain_check(doc["pairs"]["1"]) == src["validation_gain_check"]
        return
    label = f"{name} · {n}"
    main = table(ROOT / "README.md", label)
    detail = table(ROOT / "docs/results.md", label)
    assert len(main) == len(detail) == 5
    assert main[0] == detail[0] == [label, *bench.matrix.LABELS]
    scores = load(bench.matrix.ROOT / "scores.json")["panels"][panel]["scores"]
    for d in (1, 2, 3):
        hits = [scores[f"{m}-{d}"]["correct"] for m in bench.matrix.MODELS]

        high = max(hits)

        def emphasize(h, text, high=high):
            return f"**{text}**" if h == high else text

        title = f"{d} pass" if d == 1 else f"{d} passes"
        assert main[d + 1] == [title, *[emphasize(h, f"{h / n:.1%}") for h in hits]]
        assert detail[d + 1] == [title, *[emphasize(h, f"{h} / {n}") for h in hits]]


def test_conversion_code_pinned_to_measured_scripts():
    data = load(DIR / "scores.json")
    for key, sha in data["scripts_sha256"].items():
        filepath = ROOT / "experiments/inkling-v3/standard_lora" / key
        assert hashlib.sha256(filepath.read_bytes()).hexdigest() == sha
    assert (
        hashlib.sha256((MINI / "standard_lora.py").read_bytes()).hexdigest()
        == data["loader_sha256"]
    )
    assert data["column_labels"] == dict(zip(COLUMNS, LABELS, strict=True))
    assert data["columns"] == {
        key: [f"{key}-{n}" for n in range(1, 4)] for key in COLUMNS
    }
    assert data["controls"] == {
        "particle_runtime": False,
        "direct_logits": 800232,
        "ordered_logits": 800232,
        "zero_logits": 600174,
        "hosts": 24,
    }
    plan = load(DIR / "plan.json")
    assert plan["calibration"]["label_free"] and plan["calibration"]["questions"] == 896
    assert plan["primary"] == {
        m: [[v] * k for k in (1, 2, 3)] for m, v in zip(COLUMNS, GAINS, strict=True)
    }
    assert plan["adapter_sha256"] == data["source_sha256"]


def test_feedback_control_is_separate_and_time_sample_is_matched():
    scores = load(DIR / "scores.json")
    sha = hashlib.sha256((DIR / "scores.json").read_bytes()).hexdigest()
    diag = load(DIR / "feedback_control.json")
    assert diag["scores_sha256"] == sha
    assert diag["recipe"]["strengths"] == {
        "source_q_o": 0,
        "source_feedback": 0.5,
        "peft": 1,
    }
    assert diag["recipe"]["source"] == scores["source_sha256"]
    assert diag["recipe"]["files"] == scores["files"]
    assert (
        diag["choices_sha256"]
        == hashlib.sha256((DIR / "feedback_control.csv").read_bytes()).hexdigest()
    )
    with (
        (DIR / "pooled.csv").open(newline="") as f,
        (DIR / "feedback_control.csv").open(newline="") as extra,
    ):
        choices = list(csv.DictReader(f))
        rows = list(csv.DictReader(extra))
    assert [r["id"] for r in choices] == [r["id"] for r in rows]
    assert diag["n"] == len(rows) == 942
    for mode in ["full-plora-1", "distilled-lora-1"]:
        changes = diag["changes_from"][mode]
        assert changes["agreement"] == sum(
            r[mode] == e["choice"] for r, e in zip(choices, rows, strict=True)
        )
        assert (
            changes["fixed"] - changes["lost"]
            == diag["correct"] - scores["panels"]["pooled"]["scores"][mode]["correct"]
        )
    before = load(MINI / "evaluation/mini/timing.json")["challenge_fixed"]["samples"]
    timing = load(DIR / "timing.json")
    assert timing["scores_sha256"] == sha and timing["observations"] == 576
    assert [s["id"] for s in timing["samples"]] == [s["id"] for s in before]
    assert len({e["id"] for e in before}) == 64
    keys = {k for items in scores["columns"].values() for k in items}
    assert keys == timing["times"].keys()
    for s in timing["samples"]:
        assert set(s["seconds"]) == keys
        assert all(0 < t < float("inf") for t in s["seconds"].values())
    for key in keys:
        assert timing["times"][key]["total"] == sum(
            sorted(i["seconds"][key] for i in timing["samples"])
        )


def test_four_method_answer_changes(bench, tmp_path):
    m = bench.matrix
    assert m.LABELS == ("Original", "PLoRA", "Distilled", "Attention-only PLoRA")
    rows = [
        {"id": str(i), **{m.key(n, "1"): v for n, v in zip(m.MODELS, a, strict=True)}}
        for i, a in enumerate(["ABBB", "BABB", "BBAB", "BBBA", "BCDB", "DDDD", "AAAA"])
    ]
    gold = ["A"] * len(rows)
    metrics = m.tally(rows, gold, "1")
    assert metrics["all_right"] == 1 and metrics["all_wrong"] == 2
    assert metrics["only_right"] == dict.fromkeys(m.MODELS, 1)
    assert metrics["pairs"]["full-plora/distilled-lora"] == {
        "different": 3,
        "left_only": 1,
        "right_only": 1,
        "both_right": 1,
        "both_wrong_same": 3,
        "both_wrong_different": 1,
    }
    diff = tmp_path / "diff.csv"
    m.write_differences(
        diff, "validation", rows, [("Q", ["a", "b", "c", "d"], "A") for _ in rows]
    )
    with diff.open(newline="") as f:
        changed = list(csv.DictReader(f))
    assert len(changed) == 5
    assert [r["correct_methods"] for r in changed] == [*m.LABELS, ""]


@pytest.mark.parametrize("panel", ["pooled", "easy", "validation"])
def test_four_way_chart_covers_same_cases(bench, panel):
    m = bench.matrix
    doc = load(m.ROOT / "scores.json")
    chart = doc["panels"][panel]
    counts = chart["scores"]
    assert doc["labels"] == m.NAMES
    for name in ("core", "feedback", "export"):
        target = {
            "core": DIR / "scores.json",
            "feedback": MINI / "evaluation/passes/scores.json",
            "export": m.ROOT / "training_export.json",
        }[name]
        assert doc[name + "_sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert (
        doc["control"]["script"]
        == hashlib.sha256(
            (
                ROOT / "experiments/inkling-v3/standard_lora/attention_control.py"
            ).read_bytes()
        ).hexdigest()
    )
    path = m.ROOT / (panel + ".csv")
    assert chart["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with (
        path.open(newline="") as f,
        (DIR / (panel + ".csv")).open(newline="") as previous,
    ):
        rows = list(csv.DictReader(f))
        archived = list(csv.DictReader(previous))
    assert all(
        old.items() <= now.items() for old, now in zip(archived, rows, strict=True)
    )
    with (m.ROOT / "unique.csv").open(newline="") as f:
        wins = [r for r in csv.DictReader(f) if r["panel"] == panel]
    for d in m.stages(panel):
        group = chart["changes"][d]
        assert len(group["pairs"]) == 6
        assert (
            counts[m.key("attention-only", d)]["strengths"]
            == counts[m.key("full-plora", d)]["strengths"]
        )
        for name, label in m.NAMES.items():
            n = sum(r["passes"] == d and r["only_correct"] == label for r in wins)
            assert group["only_right"][name] == n
        for pair, info in group["pairs"].items():
            a, b = (m.key(name, d) for name in pair.split("/"))
            assert counts[a]["correct"] == info["both_right"] + info["left_only"]
            assert counts[b]["correct"] == info["both_right"] + info["right_only"]
            assert info["different"] == sum(r[a] != r[b] for r in rows)
            assert (
                info["different"]
                == info["left_only"] + info["right_only"] + info["both_wrong_different"]
            )
            assert (
                len(rows)
                == info["different"] + info["both_right"] + info["both_wrong_same"]
            )
    if panel == "pooled":
        export = load(m.ROOT / "training_export.json")
        assert export["matching_tensors"] == 272 and export["different_tensors"] == 0
        assert export["checkpoint_sha256"] == load(MINI / "plora.json")["raw_sha256"]
        for k, record in export["checks"].items():
            assert record["different_answers"] == record["different_option_scores"] == 0
            assert record["option_scores_sha256"] == counts[k]["logits_sha256"]
            assert record["correct"] == counts[k]["correct"]


def test_fixed_feedback_and_pairwise_tables(bench):
    """Check the tables for removing learned feedback and for individual wins."""
    m = bench.matrix
    data = load(m.ROOT / "scores.json")["panels"]
    text = (ROOT / "docs/results.md").read_text()

    def report(header):
        blocks = [x for x in text.split("\n\n") if x.startswith("| " + header)]
        assert len(blocks) == 1
        return [
            [piece.strip().replace("−", "-") for piece in line.strip("|").split("|")]
            for line in blocks[0].splitlines()[2:]
        ]

    pairs = report("Left | Right |")
    assert len(pairs) == 6
    for left, right, won, lost, both, missed, different in pairs:
        methods = [m.MODELS[m.LABELS.index(v)] for v in (left, right)]
        item = data["pooled"]["changes"]["1"]["pairs"]["/".join(methods)]
        assert list(map(int, (won, lost, both, missed, different))) == [
            item[k]
            for k in (
                "left_only",
                "right_only",
                "both_right",
                "both_wrong_different",
                "different",
            )
        ]
    contrast = report("Panel | Passes | PLoRA wins |")
    alone = report("Panel | Passes | Original |")
    assert len(alone) == len(contrast) == 6
    for row, detail in zip(contrast, alone, strict=True):
        assert row[:2] == detail[:2]
        panel, depth, plus, minus, diff, points, changed = row
        key, count = {"Challenge": ("pooled", 942), "Easy": ("easy", 256)}[panel]
        group = data[key]["changes"][depth]
        outcome = group["pairs"]["full-plora/attention-only"]
        assert [int(n) for n in detail[2:]] == [
            group["only_right"][k] for k in m.MODELS
        ]
        assert [int(plus), int(minus), int(changed)] == [
            outcome["left_only"],
            outcome["right_only"],
            outcome["different"],
        ]
        assert int(diff) == int(plus) - int(minus)
        assert points == f"{100 * int(diff) / count:+.2f}"


def test_archived_particle_setting_has_an_unambiguous_name(bench):
    for panel in ("pooled", "easy", "validation"):
        _, archive = bench.archived(panel)
        for sub in ["mini"] if panel == "validation" else ["mini", "passes"]:
            directory = MINI / "evaluation" / sub
            with (directory / (panel + ".csv")).open(newline="") as stream:
                reader = csv.DictReader(stream)
                assert "distilled" not in reader.fieldnames
                assert [r["plora-one"] for r in reader] == archive["full-plora-1"][0]
    assert bench.model_name("plora") == "full-plora"
    assert bench.model_name("distilled") == "distilled-lora"
    assert bench.model_name("attention-only") == "attention-only"


def test_export_verification_detects_mismatched_measurement(bench):
    m = bench.matrix
    panel = load(DIR / "scores.json")["panels"]["pooled"]
    m.verify_export(panel["scores"])
    panel["scores"]["full-plora-1"]["logits_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="measurements disagree"):
        m.verify_export(panel["scores"])
