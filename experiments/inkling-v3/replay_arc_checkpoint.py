"""Score an immutable ParticleGAN RAW using the original independent ARC-24 panel."""

import hashlib
from contextlib import ExitStack
from pathlib import Path

import torch
from arc_benchmark import LABELS, decoder_counts, encode, repeat_bridges
from run_empf import read

from deloop_inkling.native_inkling import BAND, set_passes, write_json
from deloop_inkling.train import load_checkpoint

PANEL_SHA = "16a7c8edc82801217aa7a6f34487f130a2dba30811db4fb06fae7a755d471827"


@torch.no_grad()
def evaluate(rt, root, arm, step):
    output = root / arm / f"arc-original24-{step}.json"
    if output.exists():
        return
    raw = root / arm / f"RAW-{step}.pt"
    if step % 200 or not (root / arm / f"FULL-{step}.pt").is_file():
        raise ValueError("score a saved 200-step checkpoint")
    frozen = read(root / arm / f"fidelity-{step}.json")
    raw_sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    if raw_sha != frozen["raw_sha256"]:
        raise ValueError("wrong RAW")
    panel_path = root.parent / "inkling-v3-empf-loop-shortcuts" / "panels.json"
    if hashlib.sha256(panel_path.read_bytes()).hexdigest() != PANEL_SHA:
        raise ValueError("frozen question panel changed")
    rows = read(panel_path)["original24"]
    manifest = read(Path(__file__).with_name("arc-challenge-24.json"))
    if [r["id"] for r in rows] != manifest["ids"] or len(rows) != 24:
        raise ValueError("unexpected ARC items")
    gain = min(
        (r for r in frozen["strength_sweep"] if r["strength"] > 0),
        key=lambda r: (r["kl_to_teacher"], r["strength"]),
    )["strength"]
    modes = [
        ("plain_t1", 1, 0.0, False),
        ("teacher_t3", 3, 0.0, False),
        ("sliders_t1", 1, 1.0, False),
        ("repeat_bridges_t1", 1, 1.0, True),
    ]
    if gain != 1.0:
        modes.extend(
            [
                ("sliders_preselected_kl", 1, gain, False),
                ("repeat_preselected_kl", 1, gain, True),
            ]
        )
    inputs = [encode(rt.tokenizer, row) for row in rows]
    items = [
        dict(
            id=row["id"],
            gold=LABELS[row["choices"]["label"].index(row["answerKey"])],
            modes={},
        )
        for row in rows
    ]
    summary = {}
    slider, _ = load_checkpoint(raw, tower=rt.model.model)
    try:
        for key, passes, g, repeat in modes:
            set_passes(rt.model, passes)
            with ExitStack() as stack:
                calls = (
                    stack.enter_context(repeat_bridges(slider, BAND, 3))
                    if repeat
                    else {}
                )
                stack.enter_context(slider.scaled(g))
                for i, (ids, labels) in enumerate(inputs):
                    with ExitStack() as capture:
                        if i == 0:
                            counts = decoder_counts(rt.model, capture)
                        logits = rt.model(
                            input_ids=ids.to(rt.device),
                            use_cache=False,
                            logits_to_keep=1,
                        ).logits[0, -1]
                    if i == 0 and (
                        counts != [passes if k in BAND else 1 for k in range(24)]
                        or (
                            repeat
                            and (
                                len(calls) != 24 or any(v != 3 for v in calls.values())
                            )
                        )
                    ):
                        raise ValueError("wrong native or slider loop count")
                    scores = logits[labels].float()
                    if not torch.isfinite(scores).all():
                        raise FloatingPointError("nonfinite choice logits")
                    choice = LABELS[scores.argmax().item()]
                    items[i]["modes"][key] = dict(
                        choice=choice,
                        correct=choice == items[i]["gold"],
                        logits=scores.tolist(),
                    )
                summary[key] = dict(
                    correct=sum(it["modes"][key]["correct"] for it in items),
                    total=len(items),
                    strength=g,
                    native_passes=passes,
                    bridge_iterations=3 if repeat else int(g > 0),
                )
            print(
                "ARC checkpoint",
                step,
                key,
                summary[key]["correct"],
                "/",
                len(items),
                flush=True,
            )
    finally:
        slider.close()
        set_passes(rt.model, 1)
    for key in summary:
        summary[key]["rescued_vs_plain"] = sum(
            not x["modes"]["plain_t1"]["correct"] and x["modes"][key]["correct"]
            for x in items
        )
        summary[key]["lost_vs_plain"] = sum(
            x["modes"]["plain_t1"]["correct"] and not x["modes"][key]["correct"]
            for x in items
        )
        summary[key]["matches_teacher_choice"] = sum(
            x["modes"]["teacher_t3"]["choice"] == x["modes"][key]["choice"]
            for x in items
        )
    write_json(
        output,
        dict(
            step=step,
            raw_sha256=raw_sha,
            manifest=manifest,
            storage=rt.storage,
            selection=f"fixed checkpoint {step}; full strength and the original benchmark's strength chosen on held-out KL before ARC",
            summary=summary,
            items=items,
        ),
    )
