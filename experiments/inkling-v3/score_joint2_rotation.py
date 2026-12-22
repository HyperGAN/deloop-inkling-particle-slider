"""Final native replay and paired ARC evaluation for the position-only experiment."""

import argparse
import os
from collections import Counter

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from checkpoint_replies import observe_replies
from compare_joint2_rotation import check
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from extend_joint2 import ARM, END, MATCHED
from joint2_positions import POLICY
from reasoning_teacher import records_from_cache
from run_anima_joint2 import SOURCE, Runtime
from run_empf import guard, read, runtime
from run_joint2_rotation import CONTROL, ROOT
from run_reasoning_screen import digest, frozen_json, measure
from score_joint2_long import BareModel, base, combine, historical_panels
from score_joint2_releases import metrics
from search_checkpoint_alpha import encoded, score
from value_path_benchmark import verify

from deloop_inkling.joint2_slider import load_joint2_checkpoint
from deloop_inkling.native_inkling import MASTER, set_passes


def roll_choices(row, shift):
    """Move just the texts. Recompute the answer index even on numeric-label questions."""
    choices = row["choices"]
    labels = choices["label"]
    values = choices["text"]
    if len(values) != 4 or len(labels) != 4 or shift not in (1, 2, 3):
        raise ValueError("expected a nonidentity four-option rotation")
    correct = labels.index(row["answerKey"])
    return {
        **row,
        "choices": {**choices, "text": values[shift:] + values[:shift]},
        "answerKey": labels[(correct - shift) % 4],
    }


def teacher_order_check(rt, panels, teacher, dest):
    """Probe sensitivity to option letters on the same questions with no adapter."""
    out = {}
    for key, (rows, sha) in panels.items():
        shifts = [1 + i % 3 for i in range(len(rows))]
        changed = [roll_choices(r, s) for r, s in zip(rows, shifts, strict=True)]
        path = dest / f"t3-reordered-{key}.json"
        settings = {
            "master": MASTER,
            "passes": 3,
            "panel": sha,
            "cyclic_left_shifts": shifts,
        }
        encoded_rows = encoded(rt, changed)
        if not path.exists():
            guard(rt.device)
            answers = score(rt, BareModel(), 0.0, encoded_rows, 3)
            frozen_json(path, {"config": settings, "outcome": answers})
        packet = read(path)
        require(settings == packet["config"], "choice order check changed")
        mapped = []
        for q, a, (_, gold, *_), s in zip(
            rows, packet["outcome"]["items"], encoded_rows, shifts, strict=True
        ):
            require(q["id"] == a["id"] and a["gold"] == gold, "remapped target changed")

            def undo(c, shift=s):
                return "ABCD"[("ABCD".index(c) + shift) % 4]

            mapped.append(
                {"id": q["id"], "gold": undo(gold), "choice": undo(a["choice"])}
            )
        out[key] = {
            "items": mapped,
            "total": len(rows),
            "correct": packet["outcome"]["correct"],
        }
    a, b = combine(teacher), combine(out)
    require(
        [(r["id"], r["gold"]) for r in a["items"]]
        == [(r["id"], r["gold"]) for r in b["items"]],
        "incorrect inverse rotation",
    )
    return {
        "total": b["total"],
        "correct": b["correct"],
        "same_answer_text": sum(
            x["choice"] == y["choice"]
            for x, y in zip(a["items"], b["items"], strict=True)
        ),
    }


def replay(rt, settings):
    folder = ROOT / ARM
    records, sha = records_from_cache(SOURCE)
    probes = records[448:]
    del records
    require(
        sha == settings["corpus_sha256"] and len(probes) == 32,
        "wrong held-out examples",
    )
    out = ROOT / "native-replay"
    out.mkdir(exist_ok=True)
    set_passes(rt.model, 1)
    tokens = rt.tensor(probes[0]["ids"])

    def plain():
        return rt.model(input_ids=tokens, use_cache=False, logits_to_keep=0).logits

    original = plain()
    for t in MATCHED:
        guard(rt.device)
        raw = verified_raw(folder, t)
        slider, meta = load_joint2_checkpoint(raw, rt.model.model)
        try:
            require(
                meta["position_policy"] == POLICY
                and meta["steps"] == t
                and meta["ema_decay"] is None,
                "unexpected RAW",
            )
            with slider.scaled(0.0):
                require(torch.equal(original, plain()), f"bypass failed at {t}")
            name = f"{ARM}-{t}"
            live = measure(rt, out, name, probes, raw, attached_slider=slider)
            require(
                live == read(ROOT / f"probe-{name}.json"),
                f"native probes differ at {t}",
            )
            if t in settings["reply_steps"]:
                observe_replies(rt, slider, folder, t)
        finally:
            slider.close()
    frozen_json(
        out / "checks.json",
        {
            "native_probes": list(MATCHED),
            "exact_zero": True,
            "raw": {str(t): digest(verified_raw(folder, t)) for t in MATCHED},
            "reply_selection": False,
            "updates": 0,
        },
    )


@torch.no_grad()
def run():
    settings = read(ROOT / "plan.json")
    proof = check()
    dest = ROOT / "arc"
    dest.mkdir(exist_ok=True)
    frozen_json(
        dest / "selection.json",
        {
            "step": END,
            "strength": 1.0,
            "rotated_sha256": proof["raw_sha256"],
            "fixed_sha256": settings["control_raw_sha256"],
            "policy": settings["selector"],
            "mse_used_in_selection": False,
            "secondary_checks": ["native T2", "T3 rotated answer order"],
        },
    )
    panels = historical_panels()
    require(
        {k: v[1] for k, v in panels.items()} == settings["arc"]["panels"],
        "test panels changed",
    )
    frozen_json(dest / "protocol.json", settings["arc"])
    rt = runtime(runtime_class=Runtime)
    require(
        rt.identity["files"]["model-00001-of-00001.safetensors"] == MASTER,
        "wrong master",
    )
    replay(rt, settings)
    inputs = {k: (encoded(rt, rows), sha) for k, (rows, sha) in panels.items()}
    results = {}
    for depth in (1, 2, 3):
        results[f"t{depth}"] = base(rt, depth, inputs, dest)
    for name, directory in (("fixed", CONTROL), ("rotated", ROOT)):
        raw = verified_raw(directory / ARM, END)
        case = (name, raw, END, 1.0, 1, 1, load_joint2_checkpoint)
        results[name] = verify(rt, case, inputs, dest)
    for name, old in [("t1", "t1"), ("t3", "t3"), ("fixed", "v21-896")]:
        for panel in panels:
            expected = read(CONTROL / "arc" / f"{old}-{panel}.json")["outcome"]
            require(
                results[name][panel] == expected, f"control changed at {name}, {panel}"
            )
    table = metrics(results, inputs)
    frozen_json(dest / "scores.json", table)
    for name, row in table.items():
        print(
            name, row["correct"], row["teacher_agreement"], row["option_kl"], flush=True
        )
    order = teacher_order_check(rt, panels, results["t3"], dest)
    counts = {
        name: dict(Counter(r["choice"] for r in combine(data)["items"]))
        for name, data in results.items()
    }
    frozen_json(
        dest / "controls.json",
        {
            "exact_archived_logits": ["t1", "t3", "fixed"],
            "choice_counts": counts,
            "teacher_reordered": order,
            "optimizer_updates": 0,
        },
    )
    print("teacher order control", order, flush=True)


@torch.no_grad()
def heldout_sweep():
    """Replay the legacy exit slider and both latest Joint2 RAWs in the same runtime."""
    import json
    from pathlib import Path

    import run_empf
    from run_anima_joint2 import PROMPTS

    from deloop_inkling.native_inkling import STRENGTHS, attach_exit_baseline, sweep

    dest = ROOT / "heldout"
    dest.mkdir(exist_ok=True)
    selected = read(ROOT / "arc/selection.json")
    baseline = ROOT.with_name("inkling-unbound-v3-deloop")
    recorded = read(baseline / "eval_post.json")["rows"]
    legacy = baseline / "deloop-slider.pt"
    require(
        digest(legacy)
        == "b026d7a4d765af878bff5ff03c535fcee495e85605c429b159fe3807f7ee8687"
        and digest(baseline / "eval_post.json")
        == "ff913fbbd86fbdcb2a20f8f874af47720b809418ef8c95e7c76f4095f91766d5",
        "legacy checkpoint or measurements changed",
    )
    prior = read(Path(__file__).with_name("prompts.json"))["heldout"]
    require(
        len(prior) == 16
        and prior == read(PROMPTS)["heldout"]
        and digest(PROMPTS)
        == read(ROOT / ARM / f"fidelity-{END}.json")["prompt_sha256"],
        "original 16 prompts changed",
    )
    run_empf.PROMPTS = PROMPTS
    checkpoints = {
        "exit": legacy,
        "fixed": verified_raw(CONTROL / ARM, END),
        "rotated": verified_raw(ROOT / ARM, END),
    }
    for key in ("fixed", "rotated"):
        require(
            selected[key + "_sha256"] == digest(checkpoints[key]), "wrong latest weight"
        )
    frozen_json(
        dest / "plan.json",
        {
            "role": "16-prompt diagnostic only, zero updates and no selection",
            "input_sha256": digest(PROMPTS),
            "teacher": 3,
            "student": 1,
            "master": MASTER,
            "strengths": list(STRENGTHS),
            "weights": {k: digest(v) for k, v in checkpoints.items()},
            "original_reported_run1": recorded,
        },
    )
    rt = runtime(runtime_class=Runtime)
    targets = None
    plain = read(ROOT / "fidelity-off.json")
    for key, path in checkpoints.items():
        guard(rt.device)
        if key == "exit":
            slider = attach_exit_baseline(rt.model, baseline)
        else:
            slider, meta = load_joint2_checkpoint(path, rt.model.model)
        try:
            if key != "exit":
                require(
                    meta["steps"] == END and meta["ema_decay"] is None,
                    "expected final RAW",
                )
            if targets is None:
                targets = run_empf.heldout_targets(rt, slider)
            rows = json.loads(
                json.dumps(sweep(rt.model, slider, *targets), allow_nan=False)
            )
        finally:
            slider.close()
        require(
            rows[0] == plain and [x["strength"] for x in rows] == list(STRENGTHS),
            "different plain pass or strengths",
        )
        if key != "exit":
            require(
                rows[-1] == read(path.with_name(f"fidelity-{END}.json"))["metrics"],
                "final strength-one diagnostic changed",
            )
        else:
            require(
                all(
                    all(
                        row["layer_exit_mse"][str(i)] == plain["layer_exit_mse"][str(i)]
                        for i in range(6, 17)
                    )
                    for row in rows
                ),
                "legacy exit slider affected an earlier layer",
            )
        frozen_json(dest / f"{key}.json", rows)
        print("heldout", key, [round(x["kl_to_teacher"], 5) for x in rows], flush=True)


@torch.no_grad()
def original_prompts():
    """Use the last saved reply checkpoint. Never score or select on text."""
    from contextlib import nullcontext
    from pathlib import Path

    from checkpoint_replies import reply_due

    dest = ROOT / "heldout"
    dest.mkdir(exist_ok=True)
    source = Path(__file__).with_name("prompts.json")
    prompts = read(source)["generation"]
    step = max(read(ROOT / "plan.json")["reply_steps"])
    require(
        step == 800
        and reply_due(step)
        and len(prompts) == 3
        and digest(source)
        == "ddf9c57764ade3e476a72f99e210f01cbe6e0cedf71c22a2492a346fcc6e69a7",
        "expected original raw prompts and scheduled checkpoint",
    )
    raw = {
        name: verified_raw(folder / ARM, step)
        for name, folder in (("fixed", CONTROL), ("rotated", ROOT))
    }
    frozen_json(
        dest / "generation-plan.json",
        {
            "step": step,
            "selection": False,
            "optimizer_updates": 0,
            "weights": {name: digest(file) for name, file in raw.items()},
            "prompts": prompts,
            "max_new_tokens": 32,
            "do_sample": False,
            "model": MASTER,
            "protocol": "unwrapped text completion, including the input prompt, skip special tokens",
        },
    )
    rt = runtime(runtime_class=Runtime)
    for name in ("plain", "fixed", "rotated", "teacher"):
        slider = None
        set_passes(rt.model, 3 if name == "teacher" else 1)
        if name in raw:
            slider, _ = load_joint2_checkpoint(raw[name], rt.model.model)
        try:
            output = []
            with slider.scaled(1.0) if slider is not None else nullcontext():
                for prompt in prompts:
                    guard(rt.device)
                    ids = rt.tokenizer(prompt, return_tensors="pt").input_ids.to(
                        rt.device
                    )
                    result = rt.model.generate(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        max_new_tokens=32,
                        do_sample=False,
                        use_cache=True,
                        eos_token_id=rt.model.config.eos_token_id,
                        pad_token_id=rt.model.config.pad_token_id,
                    )
                    output.append(
                        {
                            "prompt": prompt,
                            "ids": result[0].tolist(),
                            "text": rt.tokenizer.decode(
                                result[0], skip_special_tokens=True
                            ),
                        }
                    )
            frozen_json(dest / f"generation-{name}.json", output)
            print("original prompts", name, len(output), flush=True)
        finally:
            if slider is not None:
                slider.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--sweep",
        action="store_true",
        help="Replay all five strengths on the 16 diagnostic prompts only",
    )
    action.add_argument(
        "--original-prompts",
        action="store_true",
        help="Observe the three raw prompts at the last 200-step reply checkpoint",
    )
    args = parser.parse_args()
    if args.sweep:
        heldout_sweep()
    elif args.original_prompts:
        original_prompts()
    else:
        run()
