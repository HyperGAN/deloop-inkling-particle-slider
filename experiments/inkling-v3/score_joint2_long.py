"""Score the latest completed step on both fixed 96-question ARC panels."""

import os
from contextlib import nullcontext

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import run_empf as runner
import torch
from anima_cycle28 import load_cycle28_checkpoint
from compare_joint2_long import summarize
from compare_joint2_v20 import CONTROL_ROOT, CYCLE_ROOT
from confirm_hidden_value import MEMORY_AUDIT_SHA
from continue_memory_screen import verified_raw
from extend_joint2 import ARM, END, V20
from reasoning_benchmark import paired
from replay_arc_checkpoint import PANEL_SHA
from run_anima_joint2 import ARCHIVE, SOURCE, Runtime
from run_reasoning_screen import digest, frozen_json
from score_fresh_whole_prefix_v17 import ALIGNED
from search_checkpoint_alpha import encoded, score
from value_path_benchmark import verify
from whole_prefix_memory_slider import load_whole_prefix_checkpoint

from deloop_inkling.joint2_slider import load_joint2_checkpoint
from deloop_inkling.native_inkling import MASTER

OUTPUT = V20.output


class BareModel:
    @staticmethod
    def scaled(strength):
        if strength != 0:
            raise ValueError("plain controls require strength zero")
        return nullcontext()


def selection(report):
    rows = report["matched"]
    if report["evaluated_step"] != END or rows[-1]["step"] != END:
        raise ValueError("missing the latest checkpoint")
    return {
        "policy": report["checkpoint_policy"],
        "selected_step": END,
        "selected_sha256": rows[-1][ARM]["raw_sha256"],
        "mse_used_in_selection": False,
        "strength": 1.0,
        "arc_used_in_selection": False,
    }


def check_split(panels, corpus):
    ids = {q["id"] for rows, _ in panels.values() for q in rows}
    frozen = {q["id"] for q in corpus["train"] + corpus["probe"]}
    if (
        (len(ids), len(frozen)) != (192, 480)
        or ids & frozen
        or any(len(rows) != 96 for rows, _ in panels.values())
    ):
        raise ValueError("ARC panels overlap each other or the 448/32 corpus")


def combine(outcomes):
    items = [i for key in ("separate96", "audit96") for i in outcomes[key]["items"]]
    correct = sum(i["choice"] == i["gold"] for i in items)
    if (
        len({i["id"] for i in items}) != len(items)
        or len(items) != 192
        or any(
            len(p["items"]) != p["total"]
            or p["total"] != 96
            or p["correct"] != sum(i["choice"] == i["gold"] for i in p["items"])
            for p in outcomes.values()
        )
    ):
        raise ValueError("invalid ARC outcome")
    return {"items": items, "correct": correct, "total": len(items)}


def base(rt, depth, inputs, dest):
    name = f"t{depth}"
    results = {}
    for key, (rows, sha) in inputs.items():
        runner.guard(rt.device)
        path = dest / f"{name}-{key}.json"
        config = {
            "native_passes": depth,
            "strength": 0.0,
            "panel_sha256": sha,
            "model": MASTER,
        }
        if not path.exists():
            outcome = score(rt, BareModel(), 0.0, rows, depth)
            frozen_json(path, {"config": config, "outcome": outcome})
        packet = runner.read(path)
        if packet["config"] != config:
            raise ValueError("plain control cache changed")
        results[key] = packet["outcome"]
        print(name, key, results[key]["correct"], "/96", flush=True)
    return results


def archived_cases():
    comparison = ARCHIVE / CYCLE_ROOT / "continuation-896"
    folders = {
        "anima-cycle28": (comparison / "anima-paired-cycle28", load_cycle28_checkpoint),
        "inkling-control": (
            ARCHIVE / CONTROL_ROOT / "whole-prefix128-unified-v17",
            load_whole_prefix_checkpoint,
        ),
    }
    cases = []
    for label, (folder, loader) in folders.items():
        raw = verified_raw(folder, END)
        reference = runner.read(comparison / f"probe-{label}-{END}.json")
        if digest(raw) != reference["raw_sha256"]:
            raise ValueError("the matched reference changed")
        cases.append((label, raw, END, 1.0, 1, 1, loader))
    return cases


def historical_panels():
    """Load the two checksum-locked ARC panels in their original order."""
    sources = {
        "separate96": (
            ARCHIVE / "inkling-v3-empf-loop-shortcuts/panels.json",
            PANEL_SHA,
        ),
        "audit96": (ALIGNED / "independent96.json", MEMORY_AUDIT_SHA),
    }
    panels = {}
    for key, (path, sha) in sources.items():
        if digest(path) != sha:
            raise ValueError("wrong historical panel")
        rows = runner.read(path)
        panels[key] = (rows["new96"] if key == "separate96" else rows, sha)
    check_split(panels, runner.read(SOURCE / "data/teacher-prompts.json"))
    return panels


@torch.no_grad()
def run():
    report, _ = summarize(OUTPUT)
    chosen = selection(report)
    dest = OUTPUT / "arc"
    dest.mkdir(exist_ok=True)
    # The data and weights are selected before reading ARC answer keys.
    frozen_json(dest / "selection.json", chosen)
    panels = historical_panels()
    raw = verified_raw(OUTPUT / ARM, END)
    if digest(raw) != chosen["selected_sha256"]:
        raise ValueError("latest weight and digest disagree")
    cases = [(f"joint2-{END}", raw, END, 1.0, 1, 1, load_joint2_checkpoint)]
    cases.extend(archived_cases())
    frozen_json(
        dest / "protocol.json",
        {
            "native_controls": [1, 3],
            "passes_with_adapter": 1,
            "strength": 1.0,
            "model": MASTER,
            "bridge_iterations": 1,
            "cases": {
                name: {"step": step, "raw_sha256": digest(raw)}
                for name, raw, step, *_ in cases
            },
            "panels": {k: v[1] for k, v in panels.items()},
        },
    )
    rt = runner.runtime(runtime_class=Runtime)
    inputs = {k: (encoded(rt, rows), sha) for k, (rows, sha) in panels.items()}
    results = {"t1": base(rt, 1, inputs, dest)}
    for case in cases:
        results[case[0]] = verify(rt, case, inputs, dest)
    results["t3"] = base(rt, 3, inputs, dest)
    joined = {name: combine(outcomes) for name, outcomes in results.items()}
    scores = {}
    for name, data in joined.items():
        scores[name] = {
            "correct": data["correct"],
            "total": data["total"],
            "separate96": results[name]["separate96"]["correct"],
            "audit96": results[name]["audit96"]["correct"],
            "paired": {
                k: paired(data, joined[k])
                for k in ("t1", "anima-cycle28", "inkling-control", "t3")
            },
            "teacher_agreement": sum(
                row["choice"] == t["choice"]
                for row, t in zip(data["items"], joined["t3"]["items"], strict=True)
            ),
        }
        print(name, scores[name]["correct"], "/192", flush=True)
    frozen_json(dest / "scores.json", scores)


if __name__ == "__main__":
    run()
