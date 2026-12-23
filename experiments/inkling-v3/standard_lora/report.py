"""Join the sealed scores, frozen source controls and pinned answer keys."""

import argparse
import csv
from pathlib import Path
from statistics import fmean

import compare_passes as cp

from study_utils import check, load, record, sha

KEYS = {
    "distilled-lora-1": "one",
    "distilled-lora-2": "two",
    "distilled-lora-3": "three",
    "distilled-lora-late": "late",
    "full-plora-2": "source",
}


def observed(base, ids):
    seal = load(base / "sealed.json")
    rows = [load(base / f"{i:04d}.json") for i in range(len(ids))]
    check(
        len(rows) == seal["n"] and [r["id"] for r in rows] == ids, "Different prompts"
    )
    digest = cp.ev.ev.logit_hash(rows)
    check(digest == seal["logits_sha256"], "Logit hash mismatch")
    for r in rows:
        logits = r["logits"]
        check(
            len(logits) == 4 and r["choice"] == "ABCD"[logits.index(max(logits))],
            "Wrong answer mapping",
        )
    return [r["choice"] for r in rows], digest


def assemble(root, panel, parquet, out=None):
    ids, archived = cp.archived(panel)
    rows = [{"id": i} for i in ids]
    measured = {}
    for key, dose in cp.conditions(panel):
        if key in archived:
            values, digest = archived[key]
        else:
            mode = KEYS[key]
            origin = root / ("source" if mode == "source" else "peft")
            values, digest = observed(origin / panel / mode, ids)
        for r, value in zip(rows, values, strict=True):
            check(value in tuple("ABCD"), "Unknown answer")
            r[key] = value
        measured[key] = {"strengths": dose, "n": len(ids), "logits_sha256": digest}
    entries, _, queries = cp.ev.panel(panel, parquet)
    check([r["id"] for r in entries] == ids, "Unexpected question order")
    gold = [r[2] for r in queries]
    for k, s in measured.items():
        s["correct"] = sum(r[k] == g for r, g in zip(rows, gold, strict=True))
    pairs = {
        str(d): cp.paired(rows, gold, d)
        for d in ((1,) if panel == "validation" else cp.DEPTHS)
    }
    if panel != "validation":
        pairs["late"] = cp.paired(rows, gold, 2, True)
    if out:
        target = out / (panel + ".csv")
        with target.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    cp.show(panel, measured)
    print("Paired comparison", pairs)
    return {"scores": measured, "pairs": pairs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "out", "validation", "test", "easy"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    root = args.study
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    dist = load(root / "artifacts/distillation.json")
    proof = load(root / "peft/checked.json")
    teacher = load(root / "source/checked.json")
    check(
        not proof["particle_runtime"]
        and proof["files"] == dist["files"]
        and teacher["source"] == dist["source_sha256"]
        and proof["base"] == teacher["base"] == dist["base_sha256"],
        "Checkpoint mismatch",
    )
    check(
        sha(out / "calibration_ids.json") == dist["calibration_ids_sha256"],
        "Changed fit prompts",
    )
    for file, checksum in dist["files"].items():
        check(
            sha(root / "artifacts/standard-lora" / file) == checksum, "Changed adapter"
        )
    collection = load(root / "collection/recipe.json")
    fit = load(root / "artifacts/fit.json")
    scripts = {
        "collect.py": collection["capture"],
        "study_utils.py": collection["utils"],
        "fit.py": fit["implementation"],
        "measure.py": proof["runner"],
    }
    for file, digest in scripts.items():
        check(sha(Path(__file__).parent / file) == digest, "Different study code")
    check(
        proof["runner"] == teacher["runner"]
        and proof["loader"] == teacher["loader"] == sha(cp.HERE / "standard_lora.py")
        and fit["recipe"] == sha(root / "collection/recipe.json"),
        "Mismatched collection or loader",
    )
    record(out / "distillation.json", dist)
    panels = {
        panel: assemble(root, panel, file, out)
        for panel, file in (
            ("validation", args.validation),
            ("pooled", args.test),
            ("easy", args.easy),
        )
    }
    passed = cp.gain_check(panels["validation"]["pairs"]["1"])
    record(
        out / "scores.json",
        {
            "column_labels": dict(zip(cp.COLUMNS, cp.NAMES, strict=True)),
            "columns": {
                m: [cp.setting(m, d)[0] for d in cp.DEPTHS] for m in cp.COLUMNS
            },
            "source_sha256": dist["source_sha256"],
            "files": dist["files"],
            "peft": proof["peft"],
            "scripts_sha256": scripts,
            "loader_sha256": proof["loader"],
            "controls": {
                k: proof[k]
                for k in (
                    "zero_logits",
                    "direct_logits",
                    "ordered_logits",
                    "hosts",
                    "particle_runtime",
                )
            },
            "validation_gain_check": passed,
            "source_schedule": "0.5 on every pass",
            "student_schedule": "1 on every pass, using one fixed PEFT file",
            "late": "Additional two-pass comparison at 0 then 0.75 for PLoRA and 0 then 1.5 for LoRA",
            "panels": panels,
        },
    )
    print(
        "Validation gain check",
        passed,
        "mean projection relative SSE",
        fmean(dist["relative_sse_by_question"]),
    )


if __name__ == "__main__":
    main()
