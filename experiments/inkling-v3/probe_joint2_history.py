"""Can one pass use its own block 11 as soon as it is available? No teacher data at inference."""

import argparse
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import torch
from compare_joint2_v20 import require
from diagnose_joint2_errors import DEST, MODEL_NAME, table
from empf_shortcut import count_blocks
from joint2_diversity import ROOT
from probe_joint2_transfer import outcome
from reasoning_benchmark import paired
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import ROOTS, case, get_runtime, report
from search_checkpoint_alpha import encoded, score
from value_path_benchmark import verify

from deloop_inkling.native_inkling import set_passes

FOLDER = DEST / "causal-history"
BRANCHES = {"handoff": (11,), "rolling": tuple(range(6, 12))}


def update_history(slider, layer, events, module, args, output):
    state = slider._memory_pass
    if state is None or state.strength == 0:
        return
    hidden = output[0] if isinstance(output, tuple) else output
    previous = state.history
    require(
        slider._tower.config.loop_num_passes == 1
        and previous.shape[-2] == 1
        and previous.squeeze(-2).shape == hidden.shape
        and previous.dtype == hidden.dtype,
        "history input changed",
    )
    # Match the residual-history view's width, offset and stride. No future state
    # or teacher feature is used. The update only affects subsequent layers.
    state.history = torch.cat((previous, previous, hidden.unsqueeze(-2)), dim=-2)[
        ..., -1:, :
    ]
    require(state.history.stride() == previous.stride(), "unexpected history layout")
    events.append(layer)


@contextmanager
def refresh(slider, mode):
    events = []
    with ExitStack() as hooks:
        for i in BRANCHES[mode]:
            hooks.enter_context(
                slider._tower.layers[i].register_forward_hook(
                    partial(update_history, slider, i, events)
                )
            )
        yield events
    order = BRANCHES[mode]
    require(
        tuple(events) == order * (len(events) // len(order)),
        "unexpected history refresh order",
    )


def freeze():
    ROOTS[MODEL_NAME] = ROOT
    rows, models = table()
    FOLDER.mkdir(exist_ok=True)
    raw = case(MODEL_NAME)[1]
    plan = {
        "rows": [r["id"] for r in rows],
        "raw": digest(raw),
        "step": 896,
        "strength": 1.0,
        "native_passes": 1,
        "training_updates": 0,
        "primary": "After layer 11, use the current layer 11 exit as the history sent to layers 12 through 17. Hold all other inputs fixed.",
        "secondary": "Refresh after each of layers 6 through 11. Each previous exit is visible only to later layers.",
        "no_teacher_inputs": True,
        "source": digest(Path(__file__)),
    }
    frozen_json(FOLDER / "plan.json", plan)
    return rows, models, plan


@torch.no_grad()
def controls(rt, inputs, models):
    _, raw, _, _, _, _, load = case(MODEL_NAME)
    slider, _ = load(raw, rt.model.model)
    try:
        set_passes(rt.model, 1)
        ids = inputs[0][2].to(rt.device)

        def logits():
            return rt.model(input_ids=ids, use_cache=False, logits_to_keep=0).logits

        with slider.scaled(0.0):
            plain = logits()
        matched = score(rt, slider, 1.0, inputs[:2], 1)
        require(matched["items"] == models[MODEL_NAME][:2], "serial control changed")
        for mode, indices in BRANCHES.items():
            with refresh(slider, mode) as events:
                with slider.scaled(0.0):
                    require(
                        torch.equal(plain, logits()) and not events,
                        "refresh affected zero strength",
                    )
                with count_blocks(rt.model) as calls:
                    score(rt, slider, 1.0, inputs[:1], 1)
                require(
                    calls == [1] * 24 and events == list(indices),
                    "expected one native pass",
                )
        require(
            score(rt, slider, 1.0, inputs[:2], 1) == matched, "refresh hooks leaked"
        )
    finally:
        slider.close()
    require(torch.equal(plain, logits()), "detached T1 mismatch")
    frozen_json(
        FOLDER / "verification.json",
        {
            "strength_zero_exact": True,
            "single_pass_per_layer": True,
            "unchanged_after_removal": True,
            "training_updates": 0,
        },
    )


@torch.no_grad()
def run():
    rows, models, plan = freeze()
    rt = get_runtime()
    inputs = encoded(rt, rows)
    controls(rt, inputs, models)
    base = {k: outcome(models[k]) for k in ("t1", "t2", "t3", MODEL_NAME)}
    problem = set(read(DEST / "profile.json")["teacher_only_ids"])
    blocks = {
        f"panel-{j}": (inputs[j : j + 96], digest(FOLDER / "plan.json"))
        for j in range(0, len(rows), 96)
    }
    for mode in BRANCHES:
        guard(rt.device)
        key = (mode, *case(MODEL_NAME)[1:])
        values = verify(
            rt,
            key,
            blocks,
            FOLDER,
            gain_scope=(
                partial(refresh, mode=mode),
                {"mode": mode, "plan": plan["source"]},
            ),
        )
        base[mode] = outcome([r for block in values.values() for r in block["items"]])
        flips = paired(base[mode], base[MODEL_NAME])
        recovered = sum(
            p["id"] in problem and p["choice"] == p["gold"] for p in base[mode]["items"]
        )
        print(
            "Verified causal one-pass",
            mode,
            base[mode]["correct"],
            "correct",
            flips,
            recovered,
            "of 90",
            flush=True,
        )
    frozen_json(FOLDER / "scores.json", report(rows, base))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("stage", "score"))
    if cli.parse_args().mode == "score":
        run()
    else:
        freeze()
