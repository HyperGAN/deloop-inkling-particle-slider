"""Frozen follow-up to the validation optimum at the lowest tested scalar.

Separate the attention multiplier, predicted-memory amplitude and message
blend. Keep one verified RAW and the same native T1 forward in all cases.
Reserve a second disjoint audit before collecting any of these answers.
"""

import argparse
import fcntl
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import freeze_joint2_confirmation as reserve
import joint2_split_scoring as stage
import pyarrow.parquet as pq
import run_joint2_diversity as data
import split_joint2_confirmation as core
import torch
from compare_joint2_v20 import require
from probe_joint2_transfer import outcome
from report_joint2_content import OUT, paired_interval
from run_empf import read
from run_reasoning_screen import digest, frozen_json

from deloop_inkling.empf.loop_exit_memory_slider import MEMORY

ROOT = OUT / "gain-study"
REFERENCE = "data896"
DEFAULT = (1.0,) * 3
CENTER = (0.5,) * 3
SCALARS = (0.5, 0.4375, 0.5625, 0.375, 0.25, 0.125, 0.625, 0.75, 0.875, 1.0)
PREVIOUS = (0.5, 0.625, 0.75, 0.875, 1.0)
CONTROLS = (0, 123, 246)
N = 384


def code(gains):
    return "a{:g}-p{:g}-g{:g}".format(*gains)


def trials():
    scalar = [(k,) * 3 for k in SCALARS]
    axis = [
        tuple(alpha if j == index else 0.5 for j in range(3))
        for index in range(3)
        for alpha in (0.25, 0.75, 1.0, 0.0)
    ]
    ablations = [(0.0, 0.0, 0.5), (0.0, 0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 0.0, 0.0)]
    return [*scalar, *axis, *ablations]


def choose(counts):
    require(
        set(counts) == {code(k) for k in trials()}
        and all(type(n) is int and 0 <= n <= 247 for n in counts.values()),
        "incomplete validation",
    )
    scalar = max([(v,) * 3 for v in SCALARS], key=lambda k: counts[code(k)])
    preferred = max((v for v in trials() if min(v) > 0), key=lambda k: counts[code(k)])
    return {"scalar": code(scalar), "active": code(preferred)}


def raw():
    core.ROOTS[REFERENCE] = core.ALL[REFERENCE]
    spec = core.case(REFERENCE)
    earlier = read(core.alpha.DEST / "frozen.json")
    require(
        earlier["model"] == REFERENCE
        and earlier["strength"] == 0.5
        and earlier["raw"]
        == digest(spec[1])
        == read(core.CONFIRM / "frozen.json")["checkpoints"][REFERENCE]
        and spec[2] == 896,
        "changed leader",
    )
    return spec


def protocol():
    val = core.alpha.ROTATION / "transfer/validation.json"
    options = trials()
    require(
        len(set(options)) == len(options) == 26
        and len(read(val)) == 247
        and digest(val) == read(core.alpha.DEST / "plan.json")["validation_sha256"],
        "changed candidate grid or development panel",
    )
    return {
        "leader": REFERENCE,
        "raw": digest(raw()[1]),
        "step": 896,
        "source": digest(Path(__file__)),
        "components": [
            "attention q/o, shared over layers 6 through 17",
            "memory prediction multiplier",
            "native message blend multiplier",
        ],
        "grid": [list(x) for x in options],
        "role": "No-training follow-up prompted by 202/247 at alpha 0.5 on validation. Keep the original scalar and the first 384-case confirmation unchanged. Never select on either 384-case panel.",
        "priority": "Use most validation answers correct across all 247. Ties keep the first listed, with common strengths first. Reuse existing scalar predictions. Zero-component arms are diagnostics and cannot displace a fully active slider.",
        "comparison": "On another 384 unused ARC Challenge items, compare the best active triple with the already locked scalar 0.5. Also measure original 1, best common strength, native T1, T2, T3. No subsequent tuning on this split.",
        "frozen_grid": digest(core.alpha.DEST / "frozen.json"),
        "validation": digest(val),
        "previous_confirmation": core.PANEL_SHA,
        "no_updates": True,
        "new_panel": digest(ROOT / "panel.json"),
        "exclusions": digest(ROOT / "reserve.json"),
    }


def freeze():
    ROOT.mkdir(parents=True, exist_ok=True)
    require(
        not (core.CONFIRM / "scores.json").exists() or (ROOT / "plan.json").exists(),
        "reserve before the first confirmation results",
    )
    if not (ROOT / "reserve.json").exists():
        source = (
            reserve.ARCHIVE / "inkling-v3-arc-challenge-24/arc-challenge-test.parquet"
        )
        train = data.DATA / "teacher-prompts.json"
        require(
            digest(source) == reserve.TEST_SHA
            and digest(train) == read(data.DATA / "complete.json")["pool"]
            and digest(core.CONFIRM / "panel.json") == core.PANEL_SHA,
            "changed splits",
        )
        old = reserve.historical_panels()
        history = read(reserve.ARCHIVE / "inkling-v3-empf-loop-shortcuts/panels.json")
        excluded = (
            read(train)["train"]
            + read(reserve.SOURCE / "data/teacher-prompts.json")["probe"]
            + history["original24"]
            + history["dev48"]
            + old["separate96"][0]
            + old["audit96"][0]
            + read(core.alpha.ROTATION / "transfer/validation.json")
            + read(core.CONFIRM / "panel.json")
        )
        require(
            len(excluded)
            == len({x["id"] for x in excluded})
            == len({reserve.key(q) for q in excluded})
            == 1823,
            "prior set drift",
        )
        dataset = pq.ParquetFile(source).read(use_threads=False).to_pylist()
        fresh = reserve.disjoint(dataset, excluded, N)
        require(
            not {q["id"] for q in fresh}.intersection(q["id"] for q in excluded)
            and not {reserve.key(q) for q in fresh}.intersection(
                reserve.key(q) for q in excluded
            ),
            "question leak",
        )
        frozen_json(ROOT / "panel.json", fresh)
        frozen_json(
            ROOT / "reserve.json",
            {
                "questions": N,
                "excluded_prior_ids_and_stems": len(excluded),
                "panel": digest(ROOT / "panel.json"),
                "source": digest(source),
                "training_prompts": digest(train),
                "priority": reserve.SALT,
                "before_primary_results": True,
            },
        )
    require(
        digest(ROOT / "panel.json") == read(ROOT / "reserve.json")["panel"],
        "changed fresh questions",
    )
    frozen_json(ROOT / "plan.json", protocol())
    print("Reserved disjoint gain audit", N, "settings", len(trials()), flush=True)


class Controls:
    def __init__(self, slider, gains):
        self.slider = slider
        self.gains = gains

    @contextmanager
    def scaled(self, value):
        a, p, g = self.gains
        require(
            value == 1 and 0 <= min(self.gains) <= max(self.gains) <= 1,
            "out-of-range strength",
        )
        projections = self.slider.projections
        require(len(projections) == 25 and MEMORY in projections, "wrong adapter")
        prior = [branch.multiplier for branch in projections.values()]
        with self.slider.scaled(a) as state:
            projections[MEMORY].multiplier = p
            state.strength = g
            require(
                all(
                    b.multiplier == (p if k == MEMORY else a)
                    for k, b in projections.items()
                ),
                "wrong branch gains",
            )
            yield state
        require(
            prior == [branch.multiplier for branch in projections.values()],
            "leaked activation",
        )

    def close(self):
        self.slider.close()


def case(gains):
    _, path, tick, _, depth, bridge, load = raw()

    def prepare(file, tower):
        slider, meta = load(file, tower)
        return Controls(slider, gains), meta

    return code(gains), path, tick, 1.0, depth, bridge, prepare


def previous(value):
    key = core.alpha.strength_case(REFERENCE, value)[0]
    old = read(core.alpha.DEST / f"{key}-validation.json")
    require(
        old["config"]["checkpoint_sha256"] == digest(raw()[1])
        and old["config"]["strength"] == value
        and old["outcome"]["total"] == 247,
        "wrong existing strength",
    )
    return old["outcome"]


def finish_validation(values, checks):
    full = {}
    for gains in trials():
        k = code(gains)
        if len(set(gains)) == 1 and gains[0] in PREVIOUS:
            full[k] = previous(gains[0])
            if gains in (CENTER, DEFAULT):
                require(
                    values[k] == outcome([full[k]["items"][i] for i in checks]),
                    "shared strength changed",
                )
        else:
            full[k] = values[k]
    require(
        values[code((0.0, 0.0, 0.0))]
        == outcome(
            [
                core.alpha.closed_predictions("t1", "validation")["items"][i]
                for i in checks
            ]
        ),
        "zero strength changed",
    )
    counts = {k: v["correct"] for k, v in full.items()}
    selection = choose(counts)
    frozen_json(ROOT / "validation.json", full)
    frozen_json(
        ROOT / "decision.json",
        {
            "selection": selection,
            "counts": counts,
            "answers": digest(ROOT / "validation.json"),
            "plan": digest(ROOT / "plan.json"),
        },
    )
    print("Frozen gain decision", selection, counts, flush=True)


def decision():
    d = read(ROOT / "decision.json")
    require(
        d["selection"] == choose(d["counts"])
        and d["plan"] == digest(ROOT / "plan.json")
        and d["answers"] == digest(ROOT / "validation.json"),
        "unlocked selection",
    )
    selected = list(
        dict.fromkeys([code(CENTER), code(DEFAULT), *d["selection"].values()])
    )
    gains = {code(x): x for x in trials()}
    return [gains[k] for k in selected]


@torch.no_grad()
def run(task, phase):
    require(protocol() == read(ROOT / "plan.json"), "gain protocol changed")
    folder = ROOT / task
    if task == "validate":
        rows = read(core.alpha.ROTATION / "transfer/validation.json")
        specs = [(case(g), CONTROLS) for g in (DEFAULT, CENTER, (0.0, 0.0, 0.0))]
        specs.extend(
            (case(g), range(len(rows)))
            for g in trials()
            if len(set(g)) != 1 or g[0] not in PREVIOUS
        )
        native = []
        cache = core.HERE / "calibrate"
        selection = None
    else:
        gains = decision()
        selection = digest(ROOT / "decision.json")
        rows = read(ROOT / "panel.json")
        require(len(rows) == N, "incorrect audit")
        specs = [(case(g), range(len(rows))) for g in gains]
        native = range(len(rows))
        cache = folder
    sha = stage.plan(
        folder,
        {
            "design": digest(ROOT / "plan.json"),
            "decision": selection,
            "cases": {s[0]: list(ix) for s, ix in specs},
            "native": list(native),
            "ids": [q["id"] for q in rows],
        },
        [Path(__file__), Path(core.__file__)],
    )
    rt, traces = stage.runtime(phase, partial(core.inputs, rows, cache))
    if phase == "band":
        stage.collect(rt, folder, sha, traces, specs, native)
        return
    outputs = stage.decode(rt, folder, sha, traces, specs, native)
    if task == "validate":
        finish_validation(outputs, CONTROLS)
        return
    selected = read(ROOT / "decision.json")["selection"]
    pairs = {
        k: {
            base: paired_interval(out["items"], outputs[base]["items"])
            for base in (code(CENTER), code(DEFAULT), "t3")
            if k != base
        }
        for k, out in outputs.items()
    }
    frozen_json(ROOT / "audit.json", outputs)
    frozen_json(
        ROOT / "summary.json",
        {
            "decision": selection,
            "scores": core.report(rows, outputs),
            "paired": pairs,
            "selected": selected,
            "n": N,
            "optimizer_updates": 0,
        },
    )
    print(
        "Fresh one-pass results",
        selected,
        {k: v["correct"] for k, v in outputs.items()},
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("freeze", "validate", "audit"))
    cli.add_argument("phase", choices=("band", "suffix"), nargs="?")
    args = cli.parse_args()
    ROOT.mkdir(exist_ok=True)
    # Reserving a disjoint set is a CPU-only file operation. Actual model
    # evaluations share the same exclusive lease as the primary comparison.
    lease = ROOT / ".reserve.lock" if args.task == "freeze" else OUT / ".serial_lock"
    with lease.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.task == "freeze":
            freeze()
        else:
            require(args.phase is not None, "GPU phase required")
            run(args.task, args.phase)
