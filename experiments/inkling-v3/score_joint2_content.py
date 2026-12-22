"""Score the latest RAWs, replay matched prompts, then open a disjoint panel once."""

import argparse
import json
from pathlib import Path

import run_empf as engine
import run_joint2_content as content
import run_joint2_wide as wide
import torch
from arc_benchmark import LABELS, encode
from checkpoint_replies import observe_replies, reply_due
from compare_joint2_content import check
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from extend_joint2 import ARM, END, MATCHED
from reasoning_benchmark import paired
from run_anima_joint2 import PROMPTS, SOURCE, Runtime
from run_empf import guard, read, runtime
from run_joint2_rotation import CONTROL
from run_joint2_rotation import ROOT as ROTATION
from run_reasoning_screen import digest, frozen_json, measure
from score_joint2_long import BareModel, combine, historical_panels
from score_joint2_releases import latest
from search_checkpoint_alpha import encoded, score
from transfer_joint2_rotation import FIT, FIT_SHA, summarize
from value_path_benchmark import verify

from deloop_inkling.joint2_slider import load_joint2_checkpoint
from deloop_inkling.native_inkling import MASTER, STRENGTHS, set_passes, sweep
from deloop_inkling.wide_joint2 import load_wide_checkpoint

ROOTS = {
    "fixed": CONTROL,
    "rotated": ROTATION,
    "content": content.ROOT,
    "wide": wide.ROOT,
}
ARCHIVED = ("t1", "t2", "t3", "fixed", "rotated")
CONFIRM = content.ROOT / "confirmation"
PANEL_SHA = "dbd8a17974e130bdfabd375b6a8774d40603aec722ffa669cfc68ec33acc47ab"


def loader(name):
    if name == "history":
        from deloop_inkling.history_joint2 import load_history_checkpoint

        return load_history_checkpoint
    if name == "data896":
        name = read(ROOTS[name] / "plan.json")["parent"]
    return load_wide_checkpoint if name == "wide" else load_joint2_checkpoint


def case(name):
    return (name, latest(ROOTS[name] / ARM), END, 1.0, 1, 1, loader(name))


def get_runtime():
    rt = runtime(runtime_class=Runtime)
    require(
        rt.identity["files"]["model-00001-of-00001.safetensors"] == MASTER,
        "master changed",
    )
    return rt


def replay(rt, name, settings):
    root = ROOTS[name]
    folder = root / ARM
    location = SOURCE / "data/native-pairs"
    sha = digest(SOURCE / "data/teacher-prompts.json")
    probes = []
    for index, q in enumerate(
        read(SOURCE / "data/teacher-prompts.json")["probe"], start=448
    ):
        entry = torch.load(
            location / f"{index:03}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        require(entry["question_id"] == q["id"], "incorrect native probe")
        probes.append(entry)
    require(
        sha == read(location / "complete.json")["corpus_sha256"],
        "changed frozen inputs",
    )
    require(
        sha == settings.get("original_corpus_sha256", settings["corpus_sha256"])
        and len(probes) == 32,
        "probe split changed",
    )
    out = root / "native-replay"
    out.mkdir(exist_ok=True)
    set_passes(rt.model, 1)
    tokens = rt.tensor(probes[0]["ids"])

    def logits():
        return rt.model(input_ids=tokens, use_cache=False, logits_to_keep=0).logits

    original = logits()
    for t in MATCHED:
        guard(rt.device)
        raw = verified_raw(folder, t)
        slider, meta = loader(name)(raw, rt.model.model)
        try:
            require(
                meta["position_policy"] == settings["position_policy"]
                and meta["steps"] == t
                and meta["ema_decay"] is None
                and meta["formulation"] == settings["formulation"],
                "unexpected RAW",
            )
            with slider.scaled(0):
                require(torch.equal(original, logits()), f"bypass failed at {t}")
            label = f"{ARM}-{t}"
            live = measure(rt, out, label, probes, raw, attached_slider=slider)
            require(
                live == read(root / f"probe-{label}.json"),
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
    print("Verified native replay", name, list(MATCHED), flush=True)


def diagnostics(rt, name):
    """The original plain/single, fixed, and rotating sweeps are already frozen."""
    root = ROOTS[name]
    out = root / "heldout"
    out.mkdir(exist_ok=True)
    source = Path(__file__).with_name("prompts.json")
    gen = read(source)["generation"]
    tick = max(read(root / "plan.json")["reply_steps"])
    require(
        digest(source)
        == "ddf9c57764ade3e476a72f99e210f01cbe6e0cedf71c22a2492a346fcc6e69a7"
        and reply_due(tick)
        and tick == 800
        and len(gen) == 3
        and read(source)["heldout"] == read(PROMPTS)["heldout"]
        and digest(PROMPTS)
        == read(root / ARM / f"fidelity-{END}.json")["prompt_sha256"],
        "original prompts or cadence changed",
    )
    engine.PROMPTS = PROMPTS
    frozen_json(
        out / "plan.json",
        {
            "diagnostic_only": True,
            "reply_step": tick,
            "generation_checkpoint": digest(verified_raw(root / ARM, tick)),
            "sweep_step": END,
            "raw": digest(verified_raw(root / ARM, END)),
            "prompts": digest(source),
            "base": MASTER,
        },
    )
    set_passes(rt.model, 1)
    slider, _ = loader(name)(verified_raw(root / ARM, END), rt.model.model)
    try:
        guard(rt.device)
        targets = engine.heldout_targets(rt, slider)
        rows = json.loads(
            json.dumps(sweep(rt.model, slider, *targets), allow_nan=False)
        )
        del targets
    finally:
        slider.close()
    require(
        rows[0]
        == read(root / "fidelity-off.json")
        == read(ROTATION / "heldout/rotated.json")[0]
        and [x["strength"] for x in rows] == list(STRENGTHS)
        and rows[-1] == read(root / ARM / f"fidelity-{END}.json")["metrics"],
        "changed diagnostic endpoints",
    )
    frozen_json(out / f"{name}.json", rows)
    set_passes(rt.model, 1)
    slider, _ = loader(name)(verified_raw(root / ARM, tick), rt.model.model)
    try:
        rendered = []
        with slider.scaled(1.0):
            for prompt in gen:
                guard(rt.device)
                ids = rt.tokenizer(prompt, return_tensors="pt").input_ids.to(rt.device)
                result = rt.model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=32,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=rt.model.config.eos_token_id,
                    pad_token_id=rt.model.config.pad_token_id,
                )
                rendered.append(
                    {
                        "prompt": prompt,
                        "ids": result[0].tolist(),
                        "text": rt.tokenizer.decode(
                            result[0], skip_special_tokens=True
                        ),
                    }
                )
        frozen_json(out / f"generation-{name}.json", rendered)
    finally:
        slider.close()
    print(
        "Verified 16-prompt diagnostics and checkpoint observations", name, flush=True
    )


def controls(rt, inputs):
    """Bind saved outcomes to the prompt order. Replay three logit vectors per panel."""
    data = {}
    for label in ARCHIVED:
        guard(rt.device)
        if label in ROOTS:
            _, raw, _, _, depth, _, load = case(label)
            slider, _ = load(raw, rt.model.model)
            gain = 1.0
        else:
            slider, gain, depth = BareModel(), 0.0, int(label[-1])
        data[label] = {}
        try:
            for k, (examples, sha) in inputs.items():
                path = (
                    ROTATION
                    / ("transfer" if k == "validation" else "arc")
                    / f"{label}-{k}.json"
                )
                packet = read(path)
                cfg = packet["config"]
                require(
                    cfg["panel_sha256"] == sha
                    and cfg["native_passes"] == depth
                    and cfg.get("strength", 0) == gain,
                    "archived panel mismatch",
                )
                if label in ROOTS:
                    require(
                        cfg["checkpoint_sha256"] == digest(raw)
                        and cfg["bridge_iterations"] == 1,
                        "checkpoint mismatch",
                    )
                else:
                    require(
                        cfg.get("model", cfg.get("master")) == MASTER,
                        "wrong control master",
                    )
                outcome = packet["outcome"]
                require(
                    [(x["id"], x["gold"]) for x in outcome["items"]]
                    == [v[:2] for v in examples],
                    "wrong archived prompts",
                )
                picks = [0, len(examples) // 2, len(examples) - 1]
                actual = score(rt, slider, gain, [examples[i] for i in picks], depth)
                require(
                    actual["items"] == [outcome["items"][i] for i in picks],
                    "archived control logits changed",
                )
                data[label][k] = outcome
        finally:
            if label in ROOTS:
                slider.close()
    return data


def train_imitation(rt, name, dest):
    require(digest(FIT) == FIT_SHA, "changed training controls")
    prior = read(FIT)
    train = read(SOURCE / "data/teacher-prompts.json")["train"]
    inputs = []
    for q, old in zip(train, prior, strict=True):
        require(
            "answerKey" not in q and q["id"] == old["id"] and old["teacher"] in LABELS,
            "unexpected train labels",
        )
        inputs.append((q["id"], old["teacher"], *encode(rt.tokenizer, q)))
    result = verify(rt, case(name), {"train-teacher": (inputs, FIT_SHA)}, dest)[
        "train-teacher"
    ]
    reference = read(ROTATION / "transfer/rotated-train-teacher.json")["outcome"]
    require(
        reference["correct"] == 417 and len(inputs) == 448, "control imitation changed"
    )
    frozen_json(
        dest / "fit.json",
        {
            "target": "teacher choice, no gold labels",
            "total": len(inputs),
            "correct": result["correct"],
            "paired_vs_rotated": paired(result, reference),
        },
    )


def report(rows, results):
    table = summarize(rows, results)
    for label, data in results.items():
        table[label]["paired"] = {
            base: paired(data, ref) for base, ref in results.items() if base != label
        }
    return table


def evaluate(rt, name, settings):
    root = ROOTS[name]
    dest = root / "arc"
    panels = historical_panels()
    require(
        {k: v[1] for k, v in panels.items()} == settings["arc"]["panels"],
        "historical test panels changed",
    )
    val = ROTATION / "transfer/validation.json"
    require(
        digest(val) == settings["validation_sha256"] and len(read(val)) == 247,
        "validation changed",
    )
    panels["validation"] = (read(val), digest(val))
    inputs = {key: (encoded(rt, rows), sha) for key, (rows, sha) in panels.items()}
    data = controls(rt, inputs)
    data[name] = verify(rt, case(name), inputs, dest)
    for previous in (
        ["content", "wide", "data896", "mixed"]
        + (["combined"] if "combined" in ROOTS and name == "history" else [])
        if name in ("combined", "history")
        else ["content", "wide", "data896"]
        if name == "mixed" and "data896" in ROOTS
        else ["content", "wide"]
        if name in ("data896", "mixed")
        else ["content"]
        if name == "wide"
        else []
    ):
        require(
            (ROOTS[previous] / "arc/scores.json").exists(),
            "score the earlier candidate first",
        )
        data[previous] = verify(rt, case(previous), inputs, ROOTS[previous] / "arc")
    tests = ["separate96", "audit96"]
    test_rows = [r for k in tests for r in panels[k][0]]
    grouped = {
        label: combine({key: d[key] for key in tests}) for label, d in data.items()
    }
    valid = {label: d["validation"] for label, d in data.items()}
    output = {
        "test": report(test_rows, grouped),
        "validation": report(panels["validation"][0], valid),
        "replayed_controls": list(ARCHIVED),
        "replayed_logit_vectors": len(ARCHIVED) * len(panels) * 3,
    }
    frozen_json(dest / "scores.json", output)
    print(
        "Verified",
        name,
        [
            (
                k,
                output[k][name]["correct"],
                output[k][name]["teacher_agreement"],
                output[k][name]["option_kl"],
            )
            for k in ("test", "validation")
        ],
        flush=True,
    )


def frozen_selection(name):
    root = ROOTS[name]
    if name == "data896":
        from compare_joint2_diversity import check_data

        proof = check_data(END)
    elif name == "mixed":
        from run_joint2_mixed import check_mixed

        proof = check_mixed(END)
    elif name == "history":
        from run_joint2_history import check_history

        proof = check_history(END)
    elif name == "combined":
        from run_joint2_combined import check_combined

        proof = check_combined(END)
    else:
        proof = check(root)
    settings = read(root / "plan.json")
    dest = root / "arc"
    dest.mkdir(exist_ok=True)
    frozen_json(
        dest / "selection.json",
        {
            "step": END,
            "strength": 1.0,
            "native_passes": 1,
            "checkpoint_sha256": proof["raw_sha256"],
            "policy": settings["selector"],
            "mse_used_in_selection": False,
            "optimizer_updates": 0,
        },
    )
    return settings


@torch.no_grad()
def primary(name, mode):
    settings = frozen_selection(name)
    rt = get_runtime()
    if mode in ("primary", "all"):
        evaluate(rt, name, settings)
    if mode in ("replay", "all"):
        replay(rt, name, settings)
        diagnostics(rt, name)
    if mode in ("fit", "all"):
        train_imitation(rt, name, ROOTS[name] / "arc")


@torch.no_grad()
def confirm():
    rows = read(CONFIRM / "panel.json")
    require(
        len(rows) == 384
        and digest(CONFIRM / "panel.json")
        == read(CONFIRM / "protocol.json")["panel"]
        == PANEL_SHA,
        "confirmation changed",
    )
    hashes = {name: digest(case(name)[1]) for name in ROOTS}
    for label in ROOTS.keys() - {"fixed", "rotated"}:
        require(
            hashes[label]
            == read(ROOTS[label] / "arc/selection.json")["checkpoint_sha256"]
            and (ROOTS[label] / "arc/scores.json").exists(),
            "unfrozen primary models",
        )
    settings = {
        "native_depths": [1, 2, 3],
        "checkpoints": hashes,
        "step": END,
        "student_passes": 1,
        "strength": 1.0,
        "master": MASTER,
        "panel": PANEL_SHA,
        "no_selection": True,
    }
    frozen_json(CONFIRM / "frozen.json", settings)
    rt = get_runtime()
    inputs = encoded(rt, rows)
    results = {}
    for depth in settings["native_depths"]:
        name = f"t{depth}"
        path = CONFIRM / f"{name}-confirmation.json"
        guard(rt.device)
        cfg = {
            "master": MASTER,
            "native_passes": depth,
            "panel_sha256": PANEL_SHA,
            "strength": 0.0,
        }
        if not path.exists():
            frozen_json(
                path,
                {"config": cfg, "outcome": score(rt, BareModel(), 0.0, inputs, depth)},
            )
        packet = read(path)
        require(packet["config"] == cfg, "changed reference")
        results[name] = packet["outcome"]
        print(
            name, "confirmation", results[name]["correct"], "/", len(rows), flush=True
        )
    for label in ROOTS:
        results[label] = verify(
            rt, case(label), {"confirmation": (inputs, PANEL_SHA)}, CONFIRM
        )["confirmation"]
    scores = report(rows, results)
    frozen_json(CONFIRM / "scores.json", scores)
    print("Verified disjoint 384-question confirmation", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["primary", "replay", "fit", "all", "confirm"])
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--wide", action="store_true")
    flags.add_argument("--data896", action="store_true")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--combined", action="store_true")
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    if args.data896:
        from joint2_diversity import ROOT as DATA_ROOT

        ROOTS["data896"] = DATA_ROOT
    if args.mixed:
        from run_joint2_mixed import ROOT as MIXED_ROOT

        ROOTS["mixed"] = MIXED_ROOT
    if args.combined:
        from run_joint2_combined import ROOT as COMBINED_ROOT

        require(args.data896 and args.mixed, "include both matched parents")
        ROOTS["combined"] = COMBINED_ROOT
    if args.history:
        from cache_joint2_history import ROOT as HISTORY_ROOT

        require(args.data896 and args.mixed, "include matched reference models")
        ROOTS["history"] = HISTORY_ROOT
    if args.mode == "confirm":
        confirm()
    else:
        primary(
            "history"
            if args.history
            else "combined"
            if args.combined
            else "mixed"
            if args.mixed
            else "data896"
            if args.data896
            else "wide"
            if args.wide
            else "content",
            args.mode,
        )
