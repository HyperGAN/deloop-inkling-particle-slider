"""Score teacher imitation on added prompts and an answer-order sensitivity check."""

import argparse
import re
from pathlib import Path

import run_joint2_combined as combined
import run_joint2_diversity as expansion
import run_joint2_mixed as small
import torch
from arc_benchmark import LABELS, encode
from calibrate_joint2_strength import DEST, closed_predictions, protocol
from compare_joint2_v20 import require
from joint2_diversity import N
from reasoning_benchmark import paired
from run_empf import guard, read
from run_joint2_content import ROOT, ROTATION
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import CONFIRM, ROOTS, case, get_runtime, report
from score_joint2_long import BareModel
from search_checkpoint_alpha import encoded, score
from value_path_benchmark import verify

OUT = ROOT.with_name("inkling-joint2-v21-content-comparison")
FIT = OUT / "extra-teacher"
ORDER = OUT / "choice-order"
# Reject common positional references before comparing semantic choices.
REFERENCE = re.compile(
    r"\b(?:above|below|preceding|following (?:options?|choices?|answers?))\b"
    r"|\b(?:options?|choices?|answers?)\s+[a-d1-4]\b"
    r"|\b[a-d1-4]\s*(?:and|or|&|,)\s*[a-d1-4]\b",
    re.IGNORECASE,
)


def shift(q):
    """Move each answer one place to the left. Keep its original key with it."""
    choices = q["choices"]
    require(
        len(choices["label"]) == len(choices["text"]) == 4
        and len(set(choices["label"])) == 4
        and q["answerKey"] in choices["label"],
        "expected four labeled choices",
    )
    return {**q, "choices": {k: v[1:] + v[:1] for k, v in choices.items()}}


def eligible(q):
    return not REFERENCE.search(" ".join([q["question"], *q["choices"]["text"]]))


def outcome(items):
    require(len(items) == len({p["id"] for p in items}), "duplicate results")
    return {
        "items": items,
        "total": len(items),
        "correct": sum(r["choice"] == r["gold"] for r in items),
    }


def compare_rotation(prior, shifted):
    """Map new letters back to original option identities before comparing."""
    mapped = []
    same_letter = 0
    same_content = 0
    for old, new in zip(prior["items"], shifted["items"], strict=True):
        require(old["id"] == new["id"], "order mismatch")
        previous = {
            name: LABELS[(LABELS.index(new[name]) + 1) % 4]
            for name in ("choice", "gold")
        }
        require(previous["gold"] == old["gold"], "incorrectly moved answer")
        same_content += previous["choice"] == old["choice"]
        same_letter += new["choice"] == old["choice"]
        mapped.append({"id": new["id"], **previous})
    return {
        "items": len(mapped),
        "original": prior["correct"],
        "shifted": shifted["correct"],
        "same_content": same_content,
        "same_letter": same_letter,
        "paired": paired(outcome(mapped), prior),
    }


def freeze_order():
    val = ROTATION / "transfer/validation.json"
    require(
        digest(val) == read(ROOT / "plan.json")["validation_sha256"]
        and len(read(val)) == 247,
        "validation changed",
    )
    ORDER.mkdir(parents=True, exist_ok=True)
    selected = [q for q in read(val) if eligible(q)]
    frozen_json(ORDER / "shifted.json", [shift(q) for q in selected])
    frozen_json(
        ORDER / "plan.json",
        {
            "rows": len(selected),
            "source": digest(val),
            "shifted": digest(ORDER / "shifted.json"),
            "policy": "Rotate options left by one, dropping questions containing the recorded positional reference pattern. Compare one pass with the development leader at unit strength and native T1 and T3. No model fitting or selection from these results.",
            "exclusion_pattern": REFERENCE.pattern,
            "script": digest(Path(__file__)),
        },
    )
    return selected


@torch.no_grad()
def sensitivity():
    original = freeze_order()
    name = read(DEST / "frozen.json")["model"]
    require(
        name == protocol()["leader"] and (CONFIRM / "scores.json").exists(),
        "finish selection and primary scoring first",
    )
    moved = read(ORDER / "shifted.json")
    sha = digest(ORDER / "shifted.json")
    frozen_json(
        ORDER / "model.json",
        {
            "name": name,
            "checkpoint": digest(case(name)[1]),
            "strength": 1.0,
            "updates": 0,
        },
    )
    rt = get_runtime()
    inputs = encoded(rt, moved)
    results = {}
    for depth in (1, 3):
        label = f"t{depth}"
        path = ORDER / f"{label}-rotation.json"
        config = {
            "master": rt.identity["files"]["model-00001-of-00001.safetensors"],
            "panel_sha256": sha,
            "native_passes": depth,
        }
        if not path.exists():
            guard(rt.device)
            frozen_json(
                path,
                {
                    "config": config,
                    "outcome": score(rt, BareModel(), 0.0, inputs, depth),
                },
            )
        packet = read(path)
        require(packet["config"] == config, "control replay changed")
        results[label] = packet["outcome"]
    results[name] = verify(rt, case(name), {"rotation": (inputs, sha)}, ORDER)[
        "rotation"
    ]
    ids = {q["id"] for q in original}
    old = {
        label: outcome(
            [
                item
                for item in closed_predictions(label, "validation")["items"]
                if item["id"] in ids
            ]
        )
        for label in results
    }
    scores = {
        "original": report(original, old),
        "shifted": report(moved, results),
        "alignment": {k: compare_rotation(old[k], results[k]) for k in results},
    }
    frozen_json(ORDER / "scores.json", scores)
    print("Verified answer-order diagnostic", scores["alignment"], flush=True)


def first_half(label):
    folder = ROTATION / "transfer" if label == "rotated" else ROOTS[label] / "arc"
    packet = read(folder / f"{label}-train-teacher.json")
    require(
        packet["config"]["checkpoint_sha256"] == digest(case(label)[1])
        and packet["config"]["strength"] == 1.0
        and packet["outcome"]["total"] == N,
        "original train comparison changed",
    )
    return packet["outcome"]


@torch.no_grad()
def extra():
    FIT.mkdir(parents=True, exist_ok=True)
    manifest = expansion.DATA / "complete.json"
    rows = expansion.DATA / "teacher-prompts.json"
    require(
        digest(rows) == read(manifest)["pool"]
        and expansion.checksums() == read(manifest)["sha256"],
        "changed teacher input",
    )
    labels = ["rotated", "data896", "mixed", "combined"]
    original = {label: first_half(label) for label in labels}
    frozen_json(
        FIT / "plan.json",
        {
            "step": 896,
            "strength": 1.0,
            "depth": 1,
            "no_gold": True,
            "first_half": "original 448, seen by all four models",
            "second_half": "added 448, seen by data896 and combined only",
            "reference": "The highest native T3 option logit on the unmodified training question.",
            "manifest_sha256": digest(manifest),
            "rows_sha256": digest(rows),
            "checkpoints": {k: digest(case(k)[1]) for k in labels},
            "script": digest(Path(__file__)),
        },
    )
    rt = get_runtime()
    inputs = []
    for i, q in enumerate(read(rows)["train"][N:], start=N):
        packet = expansion.load_pair(i)
        tokens, letters = encode(rt.tokenizer, q)
        require(
            "answerKey" not in q
            and q["id"] == packet["question_id"]
            and packet["ids"] == tokens[0].tolist()
            and packet["labels"] == list(letters)
            and packet["teacher_passes"] == 3,
            "unmatched teacher labels",
        )
        y = packet["target_margins"].to(rt.device).reshape(-1)
        require(len(y) == 4 and torch.isfinite(y).all(), "invalid answer vector")
        inputs.append((q["id"], LABELS[y.argmax().item()], tokens, letters))
    require(
        len(inputs) == N
        and len(
            {r[0] for r in inputs} | {p["id"] for p in original["rotated"]["items"]}
        )
        == 2 * N,
        "expected 896 dry inputs",
    )
    groups = {
        f"extra-{i // 112}": (inputs[i : i + 112], digest(FIT / "plan.json"))
        for i in range(0, N, 112)
    }
    other = {}
    for k in labels:
        results = verify(rt, case(k), groups, FIT)
        other[k] = outcome([r for packet in results.values() for r in packet["items"]])
        frozen_json(FIT / f"{k}-extra.json", other[k])
    final = {
        k: {
            "first": original[k]["correct"],
            "added": other[k]["correct"],
            "total_matches": original[k]["correct"] + other[k]["correct"],
        }
        for k in labels
    }
    comparisons = {
        f"{k}_vs_{ref}": {
            "first": paired(original[k], original[ref]),
            "added": paired(other[k], other[ref]),
        }
        for k, ref in (
            ("data896", "rotated"),
            ("combined", "mixed"),
            ("combined", "data896"),
            ("mixed", "rotated"),
        )
    }
    frozen_json(
        FIT / "summary.json",
        {"teacher_matches": final, "pairs": comparisons, "n_per_half": N},
    )
    print("Verified matches to native T3 on both halves", final, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "extra", "sensitivity"))
    args = parser.parse_args()
    ROOTS.update(data896=expansion.ROOT, mixed=small.ROOT, combined=combined.ROOT)
    if args.action == "freeze":
        print("Verified frozen order panel", len(freeze_order()), flush=True)
    elif args.action == "extra":
        extra()
    else:
        sensitivity()
