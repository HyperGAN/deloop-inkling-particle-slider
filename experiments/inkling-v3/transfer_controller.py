"""Repeat the published 233/247 diagnostic on all 942 previously seen test items.

After the primary experiment is locked, keep the published 1,792-step adapter
at unit gain. Substitute both signals from either pass 1 or pass 2. Neither
uses student-only inference. Record each native answer and do no selection.
"""

from pathlib import Path

import torch

import confirm_controller as confirm
import controller_trial as trial
import memory_joint2_scale as oracle
import score_joint2_scale as old
from audit_controller import verify_items
from compare_joint2_v20 import require
from probe_joint2_errors import final_logits, record
from report_joint2_content import paired_interval
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json

OUT = trial.ROOT / "privileged-transfer"
EXPECTED = {"t1": 247, "t2": 558, "t3": 894, "longer-1": 711, "longer-0.5": 765}
MODES = ("from_pass1", "from_pass2")
ANCHORS = (0, 383, 384, 767, 768, 941)


def capture(model, fn, depth, expected):
    """Read the two inputs before each pass begins, in native order."""
    calls = []
    pairs = []

    def keep(_module, args):
        calls.append(args[2])
        if args[2] == 0:
            pairs.append(args[:2])

    with model.message_input.register_forward_pre_hook(keep):
        answer = fn(depth)
    require(
        answer == expected
        and calls == list(range(12)) * (depth - 1)
        and len(pairs) == depth - 1,
        "different teacher answer or native pass order",
    )
    return pairs


def question(rt, slider, query, references, i):
    qid, gold, tokens, letters = query
    tokens = tokens.to(rt.device)
    tower = rt.model.model

    def forward(passes):
        guard(rt.device)
        return record(qid, gold, final_logits(rt, tokens, letters, passes))

    with slider.scaled(0.0):
        pairs = capture(tower, forward, 3, references["t3"][i])
        if i in ANCHORS:
            (earlier,) = capture(tower, forward, 2, references["t2"][i])
            require(
                all(torch.equal(x, y) for x, y in zip(earlier, pairs[0], strict=True)),
                "pass one differs between the native T2 and T3 executions",
            )
    result = {}
    with slider.scaled(1.0):
        if i in ANCHORS:
            require(forward(1) == references["longer-1"][i], "wrong deployed control")
        for key, pair in zip(MODES, pairs, strict=True):
            with oracle.intervene(tower, pair, "both"):
                result[key] = forward(1)
    return result


def summary(rows, answers):
    reference = answers["t3"]
    counts = {}
    for name, records in answers.items():
        result = verify_items(records, rows)
        n = result["correct"]
        require(n == EXPECTED.get(name, n), "archived count changed")
        counts[name] = {
            "correct": n,
            "first768": sum(x["choice"] == x["gold"] for x in records[:768]),
            "last174": sum(x["choice"] == x["gold"] for x in records[768:]),
            "same_as_teacher": sum(
                x["choice"] == y["choice"]
                for x, y in zip(records, reference, strict=True)
            ),
            "sha256": old.answer_digest(records),
        }
    return {
        "n": len(rows),
        "results": counts,
        "paired": {
            f"{name} vs {control}": paired_interval(answers[name], answers[control])
            for name in MODES
            for control in ("longer-1", "longer-0.5", "t2", "t3")
        },
    }


@torch.no_grad()
def run():
    lock = trial.ROOT / "replication-896/summary.json"
    decision = confirm.final_choice(confirm.checked())
    require(
        read(lock)["selection"] == digest(trial.ROOT / "final-decision.json")
        and read(lock)["winner"] == decision["name"],
        "primary results must be locked first",
    )
    panels = {k: old.questions(k) for k in confirm.SPLITS}
    rows = [row for section in panels.values() for row in section]
    original = read(trial.ROOT / "proof/privileged-control.json")
    require(
        len(rows) == 942
        and original["systems"]["longer-1"]["both"]["correct"] == 233
        and original["reference"] == digest(old.OUT / "validation/outcomes.json")
        and confirm.split_check(panels) == read(trial.ROOT / "proof/disjoint.json"),
        "different diagnostic or panel",
    )
    controls = confirm.references(panels)
    originals = {
        k: [
            r
            for panel in panels
            for r in read(old.OUT / panel / k / "answer.json")["items"]
        ]
        for k in EXPECTED
    }
    require(
        all(
            verify_items(originals[k], rows)["correct"] == EXPECTED[k]
            and (k not in controls or originals[k] == controls[k])
            for k in EXPECTED
        ),
        "changed teacher, checkpoint or question order",
    )
    checkpoint = old.verified_raw(*old.MODELS["longer"])
    require(digest(checkpoint) == old.sources()["longer"], "wrong model")
    OUT.mkdir(exist_ok=True)
    plan = OUT / "plan.json"
    frozen_json(
        plan,
        {
            "primary": digest(lock),
            "published_diagnostic": digest(
                trial.ROOT / "proof/privileged-control.json"
            ),
            "source": digest(Path(__file__)),
            "intervention": digest(Path(oracle.__file__)),
            "panels": old.answer_digest(rows),
            "references": {k: old.answer_digest(v) for k, v in originals.items()},
            "control_checks": list(ANCHORS),
            "modes": list(MODES),
            "controller_inputs": [11, 17],
            "raw": digest(checkpoint),
            "strength": 1.0,
            "teacher_dependent": True,
            "selection": False,
            "optimizer_updates": 0,
        },
    )
    stamp = digest(plan)
    answers = {**originals, **{key: [] for key in MODES}}
    rt, queries = confirm.open_test(panels)
    with old.ordered(rt):
        slider, meta = old.load_joint2_checkpoint(checkpoint, rt.model.model)
        try:
            require(meta["steps"] == 1792 and meta["ema_decay"] is None, "wrong RAW")
            for i, query in enumerate(queries):
                path = OUT / f"{i:03d}.json"
                if not path.exists():
                    result = question(rt, slider, query, originals, i)
                    frozen_json(path, {"plan": stamp, "answers": result})
                packet = read(path)
                require(
                    packet["plan"] == stamp and tuple(packet["answers"]) == MODES,
                    "different intervention",
                )
                for k in MODES:
                    answers[k].append(packet["answers"][k])
        finally:
            slider.close()
    report = summary(rows, answers)
    frozen_json(OUT / "summary.json", {"plan": stamp, **report})
    print(
        "Privileged transfer",
        {k: r["correct"] for k, r in report["results"].items()},
        flush=True,
    )


if __name__ == "__main__":
    with trial.lease():
        run()
