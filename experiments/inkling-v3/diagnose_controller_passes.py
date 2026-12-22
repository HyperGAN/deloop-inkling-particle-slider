"""Attribute the fixed late-only T2 results to Q/O corrections and message blends.

On validation only, drop one component at a time without changing any saved
weight, schedule decision or test prediction. No new strengths are selected.
"""

from contextlib import contextmanager
from pathlib import Path

import torch

import controller_passes as schedule
import score_controller_passes as study
from audit_controller import verify_items
from compare_joint2_v20 import require
from probe_joint2_errors import final_logits, record
from report_joint2_content import paired_interval
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json

ROOT = study.ROOT / "components"
FIXED = {"public": 1.0, "separate": 0.75}


@contextmanager
def components(slider, attention, blend):
    """Keep native first-pass states, changing only the Q/O scale on pass two."""
    hosts = [branch for _, branch in slider._attached]
    require(len(hosts) == 24, "unexpected projection set")
    visits = []

    def enter(_layer, args, kwargs):
        supplied = args[2] if len(args) == 3 else kwargs.get("messages")
        prior = supplied is not None
        visits.append(prior)
        require(
            all(b.multiplier == (blend if prior else 0) for b in hosts),
            "changed activation order",
        )
        if prior:
            for b in hosts:
                b.multiplier = attention

    # This second hook runs after the main pass entry. Its enclosing activation
    # owns and restores the original multipliers, also on exceptions.
    with (
        schedule.two_pass(slider, 0.0, blend) as calls,
        slider._tower.layers[6].register_forward_pre_hook(enter, with_kwargs=True),
    ):
        yield
    require(
        visits == [False, True]
        and calls.predicted == 0
        and all(b.multiplier == 0 for b in hosts),
        "incorrect component activation",
    )


def case(rt, slider, query, point):
    qid, gold, tokens, letters = query
    guard(rt.device)
    with components(slider, *point):
        out = final_logits(rt, tokens.to(rt.device), letters, 2)
    return record(qid, gold, out)


@torch.no_grad()
def run():
    doc = study.decision()
    require(
        study.key(study.LATE) == "0-1"
        and doc["selected"]["separate"]["any"] == "0-0.75"
        and read(study.TEST / "summary.json")["lock"] == digest(study.LOCK),
        "need the closed study and its observed late-only schedule",
    )
    ROOT.mkdir(exist_ok=True)
    rows = read(study.trial.VAL)
    frozen_json(
        ROOT / "plan.json",
        {
            "source": digest(Path(__file__)),
            "strengths": FIXED,
            "test_complete": digest(study.TEST / "summary.json"),
            "selection": False,
            "optimizer_updates": 0,
            "validation": digest(study.trial.VAL),
            "protocol": digest(study.PLANS),
        },
    )
    rt, queries = study.old.layout.open_panel(rows, study.old.OUT / "validation/prefix")
    scores = {}
    with study.old.ordered(rt):
        for name, b in FIXED.items():
            arms = {
                "none": (0.0, 0.0),
                "attention": (b, 0.0),
                "blend": (0.0, b),
                "both": (b, b),
            }
            slider = study.load(rt, name)
            answers = {}
            try:
                for kind, point in arms.items():
                    where = ROOT / name / kind
                    where.mkdir(parents=True, exist_ok=True)
                    items = []
                    if kind in ("none", "both"):
                        prior = (
                            study.point_dir(study.VAL, name, (0.0, point[0]))
                            / "answer.json"
                        )
                        require(
                            doc["evidence"][name + "-" + study.key((0.0, point[0]))]
                            == digest(prior),
                            "changed schedule",
                        )
                        items = read(prior)["items"]
                    for i, query in enumerate(queries):
                        if kind in ("none", "both") and i not in (0, 123, 246):
                            continue
                        path = where / f"{i:03d}.json"
                        if not path.exists():
                            frozen_json(
                                path,
                                {
                                    "plan": digest(ROOT / "plan.json"),
                                    "row": case(rt, slider, query, point),
                                },
                            )
                        v = read(path)
                        require(
                            v["plan"] == digest(ROOT / "plan.json"), "unmatched config"
                        )
                        if kind in ("none", "both"):
                            require(v["row"] == items[i], "ablation control mismatch")
                        else:
                            items.append(v["row"])
                    frozen_json(where / "answer.json", verify_items(items, rows))
                    answers[kind] = items
            finally:
                slider.close()
            scores[name] = {
                k: {
                    "correct": verify_items(v, rows)["correct"],
                    "vs_native": paired_interval(v, answers["none"]),
                    "vs_both": paired_interval(v, answers["both"]),
                }
                for k, v in answers.items()
            }
            print(name, {k: v["correct"] for k, v in scores[name].items()}, flush=True)
    frozen_json(
        ROOT / "summary.json", {"plan": digest(ROOT / "plan.json"), "results": scores}
    )


if __name__ == "__main__":
    with study.trial.lease():
        run()
