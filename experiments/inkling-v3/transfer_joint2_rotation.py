"""Secondary, fixed-at-896 check on the unused ARC validation rows and training pool."""

import argparse
import json
import math
import re
import subprocess
import sys
from statistics import fmean

import torch
from arc_benchmark import LABELS, encode
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from extend_joint2 import ARM, END
from reasoning_benchmark import paired
from run_anima_joint2 import ARCHIVE, SOURCE, Runtime
from run_empf import guard, read, runtime
from run_joint2_rotation import CONTROL, CONTROL_SHA, ROOT, plan
from run_reasoning_screen import digest, frozen_json
from score_joint2_long import BareModel, historical_panels
from score_joint2_releases import log_probs
from search_checkpoint_alpha import encoded, score
from value_path_benchmark import verify

from deloop_inkling.joint2_slider import load_joint2_checkpoint
from deloop_inkling.native_inkling import MASTER

DEST = ROOT / "transfer"
VALIDATION = ARCHIVE / "inkling-v3-shortcut-search/data/validation.parquet"
VAL_SHA = "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05"
FIT = CONTROL.with_name(CONTROL.name + "-diagnosis") / "train.json"
FIT_SHA = "12ef21234423a93c9428a6653b3f08764e1f5ca8aa8c93fdf10c5bf611f808b9"


def unused(rows, excluded):
    """Keep all eligible questions, excluding matches by ID or normalized stem."""

    def stem(q):
        return re.sub(r"[^a-z0-9]", "", q["question"].casefold())

    seen = {q["id"] for q in excluded}
    stems = {stem(q) for q in excluded}
    keep = [
        q
        for q in rows
        if q["id"] not in seen
        and stem(q) not in stems
        and len(q["choices"]["label"]) == len(q["choices"]["text"]) == 4
        and q["answerKey"] in q["choices"]["label"]
    ]
    require(
        len(keep) == len({q["id"] for q in keep}) == len(set(map(stem, keep))),
        "duplicate validation question",
    )
    return keep


def prepare():
    settings = plan()
    require(settings == read(ROOT / "plan.json"), "training plan changed")
    panels = historical_panels()
    prior = read(ARCHIVE / "inkling-v3-empf-loop-shortcuts/panels.json")
    path = SOURCE / "data/teacher-prompts.json"
    require(
        digest(VALIDATION) == VAL_SHA
        and digest(path) == settings["corpus_sha256"]
        and digest(FIT) == FIT_SHA
        and read(FIT.with_name("plan.json"))["raw"] == CONTROL_SHA,
        "validation, training split or fixed comparison changed",
    )
    corpus = read(path)
    excluded = (
        corpus["train"]
        + corpus["probe"]
        + prior["dev48"]
        + prior["original24"]
        + panels["separate96"][0]
        + panels["audit96"][0]
    )
    # Decode the pinned Arrow source outside the native model runtime.
    decode = (
        "import json,sys; import pyarrow.parquet as pq; "
        "print(json.dumps(pq.ParquetFile(sys.argv[1]).read(use_threads=False).to_pylist()))"
    )
    rows = json.loads(
        subprocess.check_output([sys.executable, "-c", decode, str(VALIDATION)])
    )
    fresh = unused(rows, excluded)
    require(
        (len(rows), len(excluded), len(fresh)) == (299, 744, 247), "unexpected split"
    )
    DEST.mkdir(exist_ok=True)
    frozen_json(DEST / "validation.json", fresh)
    frozen_json(
        DEST / "plan.json",
        {
            "role": "supplementary validation and fit only, no selection",
            "validation": "all four-option ARC Challenge validation rows excluding 744 known IDs and normalized stems",
            "validation_source_sha256": VAL_SHA,
            "validation_panel_sha256": digest(DEST / "validation.json"),
            "excluded": len(excluded),
            "n": len(fresh),
            "criteria": ["correct", "teacher agreement", "four-option KL"],
            "fit": "teacher agreement only on the 448 unlabeled training inputs",
            "fixed_fit_sha256": FIT_SHA,
            "training_plan_sha256": digest(ROOT / "plan.json"),
            "strength": 1.0,
            "step": END,
            "optimizer_updates": 0,
            "controls": [1, 2, 3],
        },
    )
    return fresh, corpus["train"]


def summarize(rows, outcomes):
    ids = [(q["id"], LABELS[q["choices"]["label"].index(q["answerKey"])]) for q in rows]
    teacher = outcomes["t3"]["items"]
    report = {}
    for name, data in outcomes.items():
        items = data["items"]
        require(
            [(x["id"], x["gold"]) for x in items] == ids
            and data["total"] == len(ids)
            and data["correct"] == sum(x["choice"] == x["gold"] for x in items),
            "supplemental validation row mismatch",
        )
        kl = []
        for item, reference in zip(items, teacher, strict=True):
            p, q = log_probs(reference), log_probs(item)
            kl.append(
                math.fsum(math.exp(t) * (t - s) for t, s in zip(p, q, strict=True))
            )
        report[name] = {
            "total": len(items),
            "correct": data["correct"],
            "teacher_agreement": sum(
                a["choice"] == b["choice"] for a, b in zip(items, teacher, strict=True)
            ),
            "option_kl": fmean(kl),
        }
        if "fixed" in outcomes:
            report[name]["paired_vs_fixed"] = paired(data, outcomes["fixed"])
    return report


def training_fit(rt, train, raw):
    """Use the teacher choice as the reference. No label or key is needed."""
    prior = read(FIT)
    inputs, control = [], []
    for i, (q, old) in enumerate(zip(train, prior, strict=True)):
        packet = torch.load(
            SOURCE / f"data/native-pairs/{i:03}.pt",
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        ids, labels = encode(rt.tokenizer, q)
        require(
            "answerKey" not in q
            and q["id"] == old["id"] == packet["question_id"]
            and packet["ids"] == ids[0].tolist()
            and list(labels) == list(packet["labels"])
            and old["teacher"]
            == LABELS[packet["target_margins"].to(rt.device).argmax().item()],
            "training row or teacher changed",
        )
        inputs.append((q["id"], old["teacher"], ids, labels))
        control.append(
            {"id": q["id"], "gold": old["teacher"], "choice": old["student"]}
        )
    case = ("rotated", raw, END, 1.0, 1, 1, load_joint2_checkpoint)
    current = verify(rt, case, {"train-teacher": (inputs, FIT_SHA)}, DEST)[
        "train-teacher"
    ]
    count = sum(a["choice"] == a["gold"] for a in control)
    require(count == 417 and len(control) == 448, "control fit changed")
    return {
        "total": len(control),
        "fixed": count,
        "rotated": current["correct"],
        "paired": paired(current, {"items": control}),
    }


@torch.no_grad()
def run(fresh, train):
    selection = read(ROOT / "arc/selection.json")
    raw = verified_raw(ROOT / ARM, END)
    require(
        read(ROOT / "arc/controls.json")["optimizer_updates"] == 0
        and selection["rotated_sha256"] == digest(raw)
        and selection["fixed_sha256"] == CONTROL_SHA
        and selection["strength"] == 1.0
        and selection["step"] == END,
        "run the primary comparison on the same weights first",
    )
    frozen_json(DEST / "selection.json", selection)
    rt = runtime(runtime_class=Runtime)
    require(
        rt.identity["files"]["model-00001-of-00001.safetensors"] == MASTER,
        "wrong master",
    )
    inputs = encoded(rt, fresh)
    sha = digest(DEST / "validation.json")
    data = {}
    for depth in (1, 2, 3):
        name = f"t{depth}"
        path = DEST / f"{name}-validation.json"
        cfg = {"native_passes": depth, "master": MASTER, "panel_sha256": sha}
        guard(rt.device)
        if not path.exists():
            frozen_json(
                path,
                {"config": cfg, "outcome": score(rt, BareModel(), 0.0, inputs, depth)},
            )
        record = read(path)
        require(record["config"] == cfg, "teacher control changed")
        data[name] = record["outcome"]
        print(name, "validation", data[name]["correct"], "/", len(fresh), flush=True)
    for name, file in (("fixed", verified_raw(CONTROL / ARM, END)), ("rotated", raw)):
        case = (name, file, END, 1.0, 1, 1, load_joint2_checkpoint)
        data[name] = verify(rt, case, {"validation": (inputs, sha)}, DEST)["validation"]
    report = summarize(fresh, data)
    frozen_json(DEST / "validation-scores.json", report)
    fit = training_fit(rt, train, raw)
    frozen_json(DEST / "fit.json", fit)
    print("training agreement", fit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    args = parser.parse_args()
    fresh, train = prepare()
    if args.action == "score":
        run(fresh, train)
    else:
        print(read(DEST / "plan.json"))
