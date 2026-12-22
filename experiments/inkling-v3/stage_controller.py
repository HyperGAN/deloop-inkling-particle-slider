"""Low-memory serial ARC replay. All model math stays on a single GPU.

Split only at the exact native layer-18 input. Reuse the two BF16 residuals
with their original strides, and verify saved direct logits before importing
any answer. Each staged point gets its own execution receipt in addition to
the original scoring specification.
"""

import argparse
import shutil
from functools import partial
from pathlib import Path

import torch

import audit_controller as audit
import confirm_controller as confirm
import controller_trial as trial
import joint2_split_scoring as stage
import score_controller as score
import score_joint2_scale as old
import split_joint2_forward as split
from compare_joint2_v20 import require
from controller_trial import END, ROOT, SCREEN, STRENGTHS, TRIALS, VAL, raw
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from search_checkpoint_alpha import encoded


def cases(panel):
    trial.register()
    if panel == "validation":
        rows = {"validation": read(VAL)}
        base = {
            "panel": digest(VAL),
            "protocol": digest(ROOT / "protocol.json"),
            "source": digest(Path(score.__file__)),
            "runtime": digest(Path(old.__file__)),
            "step": SCREEN,
            "depth": 1,
            "n": 247,
            "dispatch": stage.execution()[1],
        }
        work = {}
        for name in TRIALS:
            audit.check_training(name)
            sha = digest(raw(name))
            for a in STRENGTHS:
                key = f"{name}-{a:g}"
                spec = {**base, "model": name, "raw": sha, "strength": a}
                work[key] = (name, a, score.OUT / name / f"{a:g}", spec)
        return rows, work, SCREEN
    choice = confirm.checked()
    step = SCREEN if panel == "replication-112" else END
    points, lock = confirm.systems(choice, step)
    rows = {s: old.questions(s) for s in confirm.SPLITS}
    merged = [row for subset in rows.values() for row in subset]
    frozen_json(ROOT / "proof/disjoint.json", confirm.split_check(rows))
    root = ROOT / panel
    root.mkdir(exist_ok=True)
    campaign = {
        key: confirm.spec(m, step, a, merged, lock) for key, (m, a) in points.items()
    }
    frozen_json(root / "plan.json", campaign)
    return (
        rows,
        {key: (m, a, root / key, campaign[key]) for key, (m, a) in points.items()},
        step,
    )


def inputs(rows, rt):
    traces = []
    cached = {}
    for label, subset in rows.items():
        prefix = old.OUT / label / "prefix"
        require(
            (prefix / "manifest.json").exists(), "requires original verified prefix"
        )
        batch = encoded(rt, subset)
        cached.update(old.layout.collect(rt, prefix, [q[2] for q in batch]))
        traces.extend(batch)
    require(len(traces) == len(cached), "overlapping questions")
    return traces, cached


def register(panel):
    root = ROOT / "stages" / panel
    root.mkdir(exist_ok=True, parents=True)
    rows, all_cases, step = cases(panel)
    flat = [q for part in rows.values() for q in part]
    state = root / "origin.json"
    if not state.exists():
        active = {}
        for k, (_, a, dest, spec) in all_cases.items():
            if (dest / "answer.json").exists():
                if a != 1.0:
                    continue
                direct = read(dest / "answer.json")["items"]
                anchors = {str(i): direct[i] for i in (0, 123, 246)}
                active[k] = {"check": True, "direct": anchors}
            else:
                direct = {
                    str(i): read(dest / f"{i:03d}.json")["row"]
                    for i in range(len(flat))
                    if (dest / f"{i:03d}.json").is_file()
                }
                active[k] = {"check": False, "direct": direct}
        require(any(not v["check"] for v in active.values()), "already complete")
        frozen_json(state, active)
    active = read(state)
    settings = {
        "panel": panel,
        "questions": old.answer_digest(flat),
        "step": step,
        "original_records": digest(state),
        "points": {k: all_cases[k][3] for k in active},
        "origin": digest(ROOT / "protocol.json"),
        "role": "GPU band first, then native GPU suffix. No training or changes to the scalar.",
    }
    stamp = stage.plan(
        root, settings, [Path(__file__), Path(score.__file__), Path(old.__file__)]
    )
    selected = {}
    for k, v in active.items():
        indices = (
            sorted(map(int, v["direct"])) if v["check"] else list(range(len(flat)))
        )
        selected[k] = (*all_cases[k], indices)
    return root, rows, flat, step, stamp, active, selected


@torch.no_grad()
def encode_band(rt, traces, root, step, stamp, selected):
    context, _ = stage.execution()
    with context(rt.model.model):
        for k, (model, a, _, spec, indices) in selected.items():
            if (root / k / "complete.json").exists():
                continue
            guard(rt.device)
            source = raw(model, step)
            require(digest(source) == spec["raw"], "changed checkpoint")
            adapter, meta = score.load(model, source, rt.model.model)
            try:
                require(
                    meta["steps"] == step and meta["ema_decay"] is None, "wrong weights"
                )
                with score.gain(adapter, a) as state:
                    require(
                        state.strength == a
                        and all(
                            b.multiplier == a for b in adapter.projections.values()
                        ),
                        "different gains",
                    )

                    def capture(tokens, key=k):
                        require(
                            shutil.disk_usage(root).free > 8 * 2**30,
                            "activation storage limit",
                        )
                        return {key: split.boundary(rt, tokens, 1)}

                    stage.put(rt, root, stamp, traces, k, indices, capture)
            finally:
                adapter.close()


@torch.no_grad()
def decode(ctx, traces, root, step, stamp, selected, active, flat):
    cases_ = [((key,), values[-1]) for key, values in selected.items()]
    result = stage.decode(ctx, root, stamp, traces, cases_, [])
    # Require equality for every pre-existing anchor before accepting staged rows.
    matches = {}
    for key, spec in active.items():
        indices = selected[key][-1]
        by_index = dict(zip(indices, result[key]["items"], strict=True))
        for i, expected in spec["direct"].items():
            require(by_index[int(i)] == expected, "direct logits changed on " + key)
        matches[key] = len(spec["direct"])
    evidence = {
        "plan": stamp,
        "overlap": matches,
        "exact_logit_count": 4 * sum(matches.values()),
        "outputs": {k: old.answer_digest(v["items"]) for k, v in result.items()},
    }
    frozen_json(root / "comparison.json", evidence)
    for key, (model, a, dest, spec, indices) in selected.items():
        if active[key]["check"]:
            continue
        dest.mkdir(exist_ok=True, parents=True)
        frozen_json(dest / "plan.json", spec)
        plan = digest(dest / "plan.json")
        items = result[key]["items"]
        require(
            len(items) == len(indices) == len(flat)
            and audit.verify_items(items, flat) == result[key],
            "incomplete answers",
        )
        frozen_json(
            dest / "staged-execution.json",
            {
                "stage_plan": stamp,
                "directory": str(root.relative_to(ROOT)),
                "point": key,
                "original_scoring_plan": plan,
                "execution": digest(Path(__file__)),
                "overlap_check": digest(root / "comparison.json"),
                "boundary_hashes": digest(root / key / "complete.json"),
                "output": old.answer_digest(items),
                "step": step,
                "strength": a,
                "model": model,
            },
        )
        for i, item in enumerate(items):
            frozen_json(dest / f"{i:03d}.json", {"plan": plan, "row": item})
        frozen_json(dest / "answer.json", result[key])
        print("Replayed", key, result[key]["correct"], len(items), flush=True)
    print("Saved direct A–D logits matched", evidence["exact_logit_count"], flush=True)


def verify(path, spec, result):
    packet = read(path / "staged-execution.json")
    root = ROOT / packet["directory"]
    key = packet["point"]
    evidence = read(root / "comparison.json")
    execution = read(root / "plan.json")
    require(
        packet["stage_plan"] == digest(root / "plan.json") == evidence["plan"]
        and packet["execution"]
        == digest(Path(__file__))
        == execution["source"][Path(__file__).name]
        and packet["original_scoring_plan"] == digest(path / "plan.json")
        and execution["protocol"]["points"][key] == spec
        and packet["overlap_check"] == digest(root / "comparison.json")
        and packet["boundary_hashes"] == digest(root / key / "complete.json")
        and packet["output"]
        == evidence["outputs"][key]
        == old.answer_digest(result["items"]),
        "unverified staged execution",
    )


def run(panel, phase):
    root, rows, flat, step, stamp, active, selected = register(panel)
    if phase == "decode":
        require(
            all((root / key / "complete.json").exists() for key in selected),
            "band incomplete",
        )
    model, traces = stage.runtime(phase, partial(inputs, rows))
    require(len(traces) == len(flat), "wrong question count")
    print(
        "Verified CUDA stage",
        phase,
        round(torch.cuda.memory_allocated() / 2**30, 3),
        "GiB",
        flush=True,
    )
    if phase == "band":
        encode_band(model, traces, root, step, stamp, selected)
        return
    decode(model, traces, root, step, stamp, selected, active, flat)
    if panel == "validation":
        audit.decision()
    else:
        choice = confirm.checked()
        primary, lock = confirm.systems(choice, step)
        results = confirm.references(rows)
        for k, (m, a) in primary.items():
            results[k] = audit.check_point(
                ROOT / panel / k, flat, confirm.spec(m, step, a, flat, lock)
            )["items"]
        confirm.summary(step, choice, results, primary, lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "panel", choices=("validation", "replication-112", "replication-896")
    )
    parser.add_argument("phase", choices=("band", "decode"))
    args = parser.parse_args()
    with trial.lease():
        run(args.panel, args.phase)
