"""Check whether the older controller-input intervention transfers at deployed gains.

A diagnostic on the same 247 validation questions, performed after the
comparison was locked. Supplying a teacher state is never an inference path.
"""

import fcntl
from contextlib import contextmanager
from pathlib import Path

import score_joint2_scale as scale
import torch
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from joint2_scale import ROOT, VAL
from probe_joint2_errors import final_logits, record
from report_joint2_content import OUT, paired_interval, performance
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json

from deloop_inkling.joint2_slider import load_joint2_checkpoint

DEST = ROOT / "controller-diagnostic"
SOURCE = OUT / "errors-rotation896"
MODES = ("learned", "history", "all", "both")
CONTROLS = (0, 123, 246)


def inputs(mode, actual, live):
    """Only substitute the pair seen by Inkling's message_input."""
    history, previous, index = live
    ref11, ref17 = actual
    require(
        mode in MODES
        and ref11.shape == history.shape
        and ref17.shape == previous.shape
        and ref11.dtype == history.dtype
        and ref17.dtype == previous.dtype
        and ref11.device == history.device
        and ref17.device == previous.device,
        "unexpected controller inputs",
    )
    return (
        ref11 if mode in ("history", "both") else history,
        ref17 if mode in ("all", "both") else previous,
        index,
    )


@contextmanager
def intervene(tower, pair, mode):
    seen = []

    def change(module, args):
        seen.append(args[2])
        return inputs(mode, pair, args)

    with tower.message_input.register_forward_pre_hook(change):
        yield
    require(seen == list(range(12)), "incorrect controller order")


def teacher(rt, tokens, letters, qid, gold, reference):
    pairs = []

    def capture(layer, args):
        if args[2] == 0:
            pairs.append(args[:2])

    with rt.model.model.message_input.register_forward_pre_hook(capture):
        answer = record(qid, gold, final_logits(rt, tokens, letters, 3))
    require(len(pairs) == 2 and answer == reference, "native T3 control changed")
    return pairs[1]


def arms(selected):
    return {
        "control": [0.5, 1.0],
        "longer": list(dict.fromkeys([0.5, 1.0, selected["longer"]])),
    }


def protocol():
    choices = scale.locked()
    val = read(VAL)
    require(
        len(val) == 247
        and [row["id"] for row in val]
        == read(SOURCE / "interventions.json")["question_ids"][192:],
        "validation split drift",
    )
    return {
        "purpose": "Validation-only attribution after selection. No tuning. Supply the observed pass-two layer 11 or 17 controller inputs, leaving all student gains and Q/O branches unchanged.",
        "source": digest(Path(__file__)),
        "selection": digest(scale.LOCK),
        "raw": scale.sources(),
        "panel": digest(VAL),
        "scores": digest(scale.OUT / "validation/outcomes.json"),
        "benchmark": scale.benchmark_check(),
        "modes": list(MODES),
        "arms": arms(choices),
        "older_controls": {
            str(i): digest(SOURCE / f"memory/{i + 192:03}.json") for i in range(247)
        },
        "recheck": list(CONTROLS),
        "optimizer_updates": 0,
    }


def summarize(records, reference):
    output = {}
    for name, packets in records.items():
        by_mode = {mode: [p[mode] for p in packets] for mode in MODES}
        output[name] = {
            mode: {
                **performance(rows, reference),
                "vs_learned": paired_interval(rows, by_mode["learned"]),
            }
            for mode, rows in by_mode.items()
        }
    return output


@torch.no_grad()
def run():
    DEST.mkdir(exist_ok=True)
    plan = protocol()
    frozen_json(DEST / "plan.json", plan)
    refs = read(scale.OUT / "validation/outcomes.json")
    model, queries = scale.layout.open_panel(read(VAL), scale.OUT / "validation/prefix")
    records = {}
    with scale.ordered(model):
        for label, gains in plan["arms"].items():
            folder, tick = scale.MODELS[label]
            slider, meta = load_joint2_checkpoint(
                verified_raw(folder, tick), model.model.model
            )
            try:
                require(
                    meta["steps"] == tick and meta["ema_decay"] is None, "wrong RAW"
                )
                for i, (qid, gold, ids, letters) in enumerate(queries):
                    pair = None
                    tokens = ids.to(model.device)
                    for a in gains:
                        key = scale.key(label, a)
                        output = DEST / f"{key}-{i:03d}.json"
                        known = label == "control" and a == 1.0
                        if not output.exists():
                            if known:
                                original = read(SOURCE / f"memory/{i + 192:03}.json")
                                prior = {m: original[m] for m in MODES}
                            if known and i not in CONTROLS:
                                packet = prior
                            else:
                                guard(model.device)
                                if pair is None:
                                    pair = teacher(
                                        model,
                                        tokens,
                                        letters,
                                        qid,
                                        gold,
                                        refs["t3"]["items"][i],
                                    )
                                packet = {}
                                for mode in MODES:
                                    guard(model.device)
                                    with (
                                        slider.scaled(a),
                                        intervene(model.model.model, pair, mode),
                                    ):
                                        result = final_logits(model, tokens, letters, 1)
                                    packet[mode] = record(qid, gold, result)
                                if known:
                                    require(
                                        packet == prior,
                                        "new hook disagrees with earlier unit-strength intervention",
                                    )
                            require(
                                packet["learned"] == refs[key]["items"][i],
                                "changed natural student",
                            )
                            frozen_json(output, packet)
                        stored = read(output)
                        require(
                            set(stored) == set(MODES)
                            and stored["learned"] == refs[key]["items"][i]
                            and all(
                                (r["id"], r["gold"]) == (qid, gold)
                                for r in stored.values()
                            ),
                            "invalid intervention output",
                        )
                        records.setdefault(key, []).append(stored)
                print(
                    "Matched native T3 and student validation logits", label, flush=True
                )
            finally:
                slider.close()
    require(plan == protocol(), "frozen inputs changed")
    results = summarize(records, refs["t3"]["items"])
    frozen_json(DEST / "summary.json", results)
    print(
        "Validation diagnoses",
        {k: {m: r["correct"] for m, r in row.items()} for k, row in results.items()},
        flush=True,
    )


if __name__ == "__main__":
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
