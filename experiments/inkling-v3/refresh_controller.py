"""Single-pass check using this traversal's real layer 11 for layers 12 through 17.

The only intervention is replacing history after the model has produced its
own layer-11 output. The exit prediction and all 24 Q/O scales stay fixed.
"""

import gc
from contextlib import contextmanager
from pathlib import Path

import torch

import confirm_controller as confirm
import controller_trial as trial
import score_controller as score
import score_controller_passes as paired
from audit_controller import verify_items
from compare_joint2_v20 import require
from probe_joint2_errors import final_logits, record
from report_joint2_content import paired_interval
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json

OUT = trial.ROOT / "refresh"
PRIMARY = 0.5


@contextmanager
def current_history(tower):
    """One scoped forward. Preserve both original estimates until layer 11 exits."""
    require(
        tower.config.loop_num_passes == 1 and not torch.is_grad_enabled(),
        "only T1 evaluation",
    )
    middle = None
    calls = 0

    def capture(_module, _args, result):
        nonlocal middle
        require(calls == 6 and middle is None, "unexpected history boundary")
        h = result[0] if isinstance(result, tuple) else result
        middle = h.unsqueeze(-2)

    def substitute(_module, args):
        nonlocal calls
        history, previous, offset = args
        require(
            calls == offset and (offset < 6) == (middle is None),
            "unexpected controller order",
        )
        calls += 1
        if middle is None:
            return None
        require(
            middle.shape == history.shape
            and middle.dtype == history.dtype
            and middle.device == history.device,
            "changed input geometry",
        )
        return middle, previous, offset

    with (
        tower.layers[11].register_forward_hook(capture),
        tower.message_input.register_forward_pre_hook(substitute),
    ):
        yield
    require(calls == 12 and middle is not None, "incomplete single pass")


def run_point(rt, slider, rows, queries, a, reference, dest):
    dest.mkdir(exist_ok=True, parents=True)
    plan = dest / "plan.json"
    frozen_json(
        plan,
        {
            "protocol": digest(OUT / "protocol.json"),
            "scale": a,
            "questions": paired.old.answer_digest(rows),
            "control": digest(reference),
        },
    )
    stamp = digest(plan)
    base = read(reference)["items"]
    require(verify_items(base, rows) == read(reference), "wrong reference")
    items = []
    paired.set_passes(rt.model, 1)
    with slider.scaled(a):
        for i, (qid, gold, ids, letters) in enumerate(queries):
            path = dest / f"{i:03d}.json"
            if not path.exists():
                guard(rt.device)
                tokens = ids.to(rt.device)

                with current_history(rt.model.model):
                    row = record(qid, gold, final_logits(rt, tokens, letters, 1))
                if i in (0, len(rows) // 2, len(rows) - 1):
                    require(
                        record(qid, gold, final_logits(rt, tokens, letters, 1))
                        == base[i],
                        "unchanged student anchor drift",
                    )
                frozen_json(path, {"plan": stamp, "row": row})
            saved = read(path)
            require(saved["plan"] == stamp, "wrong single-pass plan")
            items.append(saved["row"])
    result = verify_items(items, rows)
    frozen_json(dest / "answer.json", result)
    return {
        "base": read(reference)["correct"],
        "correct": result["correct"],
        "paired": paired_interval(items, base),
        "answer": digest(dest / "answer.json"),
    }


@torch.no_grad()
def run():
    OUT.mkdir(exist_ok=True)
    raw = trial.raw("separate", 896)
    chosen = read(trial.ROOT / "final-decision.json")
    require(
        digest(raw) == chosen["raw"] and max(chosen["scores"].values()) == 204,
        "changed control",
    )
    frozen_json(
        OUT / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "raw": digest(raw),
            "optimizer_updates": 0,
            "native_passes": 1,
            "validation": digest(trial.VAL),
            "input": "Use current layer 11 at message offsets 6 to 11 only.",
            "primary": PRIMARY,
            "diagnostic": 1.0,
            "test_rule": "Only if 0.5 beats the earlier best single-pass validation (204/247), replay 0.5 on 942 with no further search.",
            "previous": digest(paired.TEST / "summary.json"),
        },
    )
    old = paired.old
    rows = read(trial.VAL)
    rt, queries = old.layout.open_panel(rows, old.OUT / "validation/prefix")
    results = {}
    with old.ordered(rt):
        slider, _ = score.load("separate", raw, rt.model.model)
        try:
            for a in (PRIMARY, 1.0):
                tag = f"{a:g}"
                path = trial.ROOT / "final-validation" / tag / "answer.json"
                require(
                    digest(path) == chosen["answers"][tag], "different archived model"
                )
                results[tag] = run_point(
                    rt, slider, rows, queries, a, path, OUT / "validation" / tag
                )
        finally:
            slider.close()
    frozen_json(OUT / "validation/summary.json", results)
    print("Current layer 11 on validation", results, flush=True)
    if results["0.5"]["correct"] <= 204:
        return
    del slider, rt, queries

    gc.collect()
    torch.cuda.empty_cache()
    panels, rows = paired.panels()
    rt, queries = confirm.open_test(panels)
    with old.ordered(rt):
        slider, _ = score.load("separate", raw, rt.model.model)
        try:
            path = trial.ROOT / "replication-896/latest-0.5/answer.json"
            result = run_point(rt, slider, rows, queries, PRIMARY, path, OUT / "test")
        finally:
            slider.close()
    frozen_json(OUT / "test/summary.json", result)
    print("Current layer 11 on replication", result, flush=True)


if __name__ == "__main__":
    with trial.lease():
        run()
