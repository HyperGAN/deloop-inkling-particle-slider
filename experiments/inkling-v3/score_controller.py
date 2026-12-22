"""Run serial ARC validation for the controller comparison. Reuse only exact archived rows."""

import argparse
from pathlib import Path

import torch
from deloop_inkling.native_inkling import set_passes

import score_joint2_scale as original
from compare_joint2_v20 import require
from controller_trial import (
    CONTROLS,
    ROOT,
    SCREEN,
    STRENGTHS,
    TRIALS,
    VAL,
    lease,
    raw,
    register,
)
from probe_joint2_errors import final_logits, record
from probe_joint2_transfer import outcome
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json

OUT = ROOT / "validation"
OLD = original.ROOT
SERIAL = (
    OLD.with_name("inkling-joint2-v21-content-comparison") / "throughput/serial/112"
)


def load(name, path, tower):
    if name == "single":
        from deloop_inkling.joint2_slider import load_joint2_checkpoint

        return load_joint2_checkpoint(path, tower)
    if name == "shared":
        from deloop_inkling.history_joint2 import load_history_checkpoint

        return load_history_checkpoint(path, tower)
    from deloop_inkling.controller_joint2 import load_controller_checkpoint

    return load_controller_checkpoint(path, tower, variant=name)


def archive(name, alpha, queries):
    if name == "single" and alpha in (0.5, 1.0):
        f = OLD / f"validation-curve/896-112-{alpha:g}/outcomes.json"
        require(
            read(OLD / "validation-curve/plan.json")["raw"][f"896-112-{alpha:g}"]
            == digest(raw(name)),
            "mismatched archive",
        )
        return read(f)["items"]
    if name == "shared" and alpha == 1.0:
        old = read(SERIAL / "history.json")
        require(old["raw"] == digest(raw(name)), "mismatched shared model")
        items = {x["id"]: x for x in old["outcome"]["items"]}
        return [items[r[0]] for r in queries]
    return None


def gain(slider, a):
    return (original.scalar.AlphaReplay(slider) if a > 1 else slider).scaled(a)


def run_point(rt, queries, slider, alpha, dest, spec, prior=None):
    dest.mkdir(exist_ok=True, parents=True)
    frozen_json(dest / "plan.json", spec)
    stamp = digest(dest / "plan.json")
    items = list(prior) if prior else [None] * len(queries)
    indices = (
        range(len(queries)) if not prior else (0, len(queries) // 2, len(queries) - 1)
    )
    with gain(slider, alpha) as state:
        require(
            state.strength == alpha
            and all(p.multiplier == alpha for p in slider.projections.values()),
            "mixed strengths",
        )
        for i in indices:
            qid, gold, tokens, letters = queries[i]
            path = dest / f"{i:03d}.json"
            if not path.exists():
                guard(rt.device)
                y = final_logits(rt, tokens.to(rt.device), letters, 1)
                frozen_json(path, {"plan": stamp, "row": record(qid, gold, y)})
            saved = read(path)
            require(
                saved["plan"] == stamp and (not prior or prior[i] == saved["row"]),
                "serial output or provenance differs",
            )
            items[i] = saved["row"]
    require(
        len(items) == len(queries)
        and all(
            (r["id"], r["gold"]) == q[:2]
            and r["choice"] == "ABCD"[r["logits"].index(max(r["logits"]))]
            for r, q in zip(items, queries, strict=True)
        ),
        "query mismatch",
    )
    result = outcome(items)
    frozen_json(dest / "answer.json", result)
    print(
        dest.parent.name,
        dest.name,
        result["correct"],
        "/",
        len(items),
        "archived" if prior else "new",
        flush=True,
    )
    return result


@torch.no_grad()
def validate(names, alphas):
    plan = register()
    require(
        set(names) <= set(TRIALS) and set(alphas) <= set(STRENGTHS),
        "unregistered trial",
    )
    paths = {k: raw(k) for k in names}
    out = OUT
    out.mkdir(exist_ok=True)
    template = {
        "panel": digest(VAL),
        "protocol": digest(ROOT / "protocol.json"),
        "source": digest(Path(__file__)),
        "runtime": digest(Path(original.__file__)),
        "step": SCREEN,
        "depth": 1,
        "n": 247,
        "dispatch": original.stage.execution()[1],
    }
    require(
        (original.OUT / "validation/prefix/manifest.json").exists(),
        "missing preverified prefix",
    )
    rt, queries = original.layout.open_panel(
        read(VAL), original.OUT / "validation/prefix"
    )
    require(len(queries) == plan["n"], "unexpected validation count")
    set_passes(rt.model, 1)
    with original.ordered(rt):
        for name in names:
            slider, meta = load(name, paths[name], rt.model.model)
            try:
                require(
                    meta["steps"] == SCREEN and meta["ema_decay"] is None,
                    "incorrect step",
                )
                for alpha in alphas:
                    spec = {
                        **template,
                        "model": name,
                        "raw": digest(paths[name]),
                        "strength": alpha,
                    }
                    run_point(
                        rt,
                        queries,
                        slider,
                        alpha,
                        out / name / f"{alpha:g}",
                        spec,
                        archive(name, alpha, queries) if name in CONTROLS else None,
                    )
            finally:
                slider.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=TRIALS)
    p.add_argument("--strengths", nargs="+", type=float, default=STRENGTHS)
    a = p.parse_args()
    with lease():
        validate(a.models, a.strengths)
