"""Compare 896-update adapters with exactly the same late-only schedule.

Use the clean inference environment. The new 896 is stripped of both learned
memory heads. The control is the original public 896, using its Q/O and gains.
The only schedule is the new model's existing pick. Check every option logit
against the prior run after both native predictions have been saved.
"""

import hashlib
import json
import os
from importlib.util import find_spec
from pathlib import Path
from statistics import median
from time import perf_counter

import evaluate_arc
import inkling_deloop as ink
import torch

import late_controller as late

ROOT = Path(os.environ["NEW"]) / "two-pass"
DEST = ROOT / "late"
RUNS = Path(os.environ["RUNS"])
CONTROL_SHA = "60bf979cc18999c354132771401da9f8c80e6e1e5adb9675fb43c3e35011aab3"
CONTROL_RAW = "115aa043a9793a6f5ca2b0bbe6d22e9d2504416796f39b9c28efe4a63bec7969"
LOCK = "79a3e561d930274685b61a815927a1a3a774410cd8e2037de7fbef95ceaabd9f"
T3_ANCHORS = (0, 96, 192, 288, 383, 384, 480, 576, 672, 767, 768, 941)
PANELS = {
    "validation": RUNS / "inkling-v3-shortcut-search/data/validation.parquet",
    "pooled": RUNS / "inkling-v3-arc-challenge-24/arc-challenge-test.parquet",
}


def check(value, why):
    if not value:
        raise ValueError(why)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    if path.exists():
        check(read(path) == data, f"receipt changed at {path}")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temp.replace(path)


def plan():
    check(
        all(
            find_spec(k) is None
            for k in ("particle_sliders", "particlegan", "deloop_inkling")
        )
        and sha(ROOT / "strengths.json")
        == LOCK
        == read(ROOT / "test/summary.json")["lock"]
        and read(ROOT / "strengths.json")["selected"]["separate"]["any"] == "0-0.75"
        and sha(ink.ROOT / "joint2-896.safetensors") == CONTROL_SHA
        and ink.SPEC["adapters"]["896"]["raw_sha256"] == CONTROL_RAW
        and sha(DEST / "separate-896-late.safetensors") == late.SHA,
        "wrong environment, weights or schedule",
    )
    controls = {
        "source": sha(Path(__file__)),
        "late": sha(Path(late.__file__)),
        "base_code": sha(Path(ink.__file__)),
        "export": sha(DEST / "export.json"),
        "control": CONTROL_SHA,
        "separate": late.SHA,
        "selection": LOCK,
        "paired_after_test": sha(ROOT / "test/summary.json"),
        "optimizer_updates": 0,
        "native_passes": 2,
        "strength": [0, 0.75],
        "protocol": "Recheck every native logit on validation and pooled questions. Matched 896 at the new RAW's schedule. No tuning. T3 timing only after all answers saved.",
        "timing_indices": list(T3_ANCHORS),
        "questions": {k: sha(p) for k, p in PANELS.items()},
    }
    save(DEST / "plan.json", controls)
    return sha(DEST / "plan.json")


def full(model, ids):
    return model(input_ids=ids, use_cache=False, logits_to_keep=0).logits


def measure(model, ids, letters, state):
    with (
        late.late_only(model, state)
        if state is not None
        else ink.configured(model, passes=3, strength=0)
    ):
        torch.cuda.synchronize()
        start = perf_counter()
        y = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
    return y[0, -1, letters].float().tolist(), elapsed


def both(model, tokenizer, states, manifest, panel, rows):
    folder = DEST / panel
    folder.mkdir(exist_ok=True)
    items = {k: [] for k in states}
    for i, (q, options, gold, record) in enumerate(rows):
        path = folder / f"{i:03d}.json"
        if not path.exists():
            ids, letters = ink.encode_question(tokenizer, q, options)
            x = torch.tensor([ids], device="cuda:0")
            packet = {}
            for key in list(states) if i % 2 == 0 else list(reversed(states)):
                logits, elapsed = measure(model, x, letters, states[key])
                packet[key] = {
                    "row": {
                        "id": record["id"],
                        "gold": gold,
                        "choice": "ABCD"[logits.index(max(logits))],
                        "logits": logits,
                    },
                    "seconds": elapsed,
                }
            save(path, {"plan": manifest, "predictions": packet})
        pair = read(path)
        check(
            pair["plan"] == manifest and pair["predictions"].keys() == states.keys(),
            "mixed predictions",
        )
        for key, data in pair["predictions"].items():
            row = data["row"]
            check((row["id"], row["gold"]) == (record["id"], gold), "unaligned inputs")
            items[key].append(row)
    save(folder / "answers.json", items)
    return items


def timing(model, tokenizer, state, rows, predicted):
    """Measure separate, interleaved completed forwards. Never pass features between models."""
    seconds = {"t3": [], "late": []}
    for j, i in enumerate((T3_ANCHORS[0], *T3_ANCHORS)):
        q, options, _, entry = rows[i]
        ids, letters = ink.encode_question(tokenizer, q, options)
        x = torch.tensor([ids], device="cuda:0")
        for arm in ("t3", "late") if j % 2 else ("late", "t3"):
            logits, duration = measure(
                model, x, letters, None if arm == "t3" else state
            )
            if arm == "t3":
                check(
                    "ABCD"[logits.index(max(logits))] == entry["t3"],
                    "T3 prediction mismatch",
                )
            else:
                check(logits == predicted[i]["logits"], "late-only timing mismatch")
            if j:
                seconds[arm].append(duration)
    return {
        "seconds": seconds,
        "median_seconds": {k: median(v) for k, v in seconds.items()},
        "median_paired_ratio": median(
            a / b for a, b in zip(seconds["late"], seconds["t3"], strict=True)
        ),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
    }


@torch.no_grad()
def main():
    manifest = plan()
    check(not (DEST / "summary.json").exists(), "native comparison already complete")
    data = {k: evaluate_arc.load_panel(k, p) for k, p in PANELS.items()}
    model, tokenizer = ink.load_base(Path(os.environ["BASE"]), "cuda:0")
    states = {
        "control": ink.read_adapter("896", torch.device("cuda:0")),
        "separate": late.weights(DEST / "separate-896-late.safetensors", "cuda:0"),
    }
    ids, _ = ink.encode_question(tokenizer, *data["pooled"][0][:2])
    probe = torch.tensor([ids], device="cuda:0")
    with ink.configured(model, passes=2, strength=0):
        ref = full(model, probe)
    check(torch.isfinite(ref).all(), "invalid reference")
    for state in states.values():
        with late.late_only(model, state, 0):
            check(torch.equal(ref, full(model, probe)), "T2 bypass mismatch")
    zero_exact = ref.numel()
    del ref
    pairs = {k: both(model, tokenizer, states, manifest, k, v) for k, v in data.items()}
    result = {}
    for k, responses in pairs.items():
        earlier = "validation" if k == "validation" else "test"
        ref = read(ROOT / earlier / "separate/0-0.75/answer.json")["items"]
        check(responses["separate"] == ref, "native independent-head logits changed")
        result[k] = {
            "verified_logits": 4 * len(ref),
            "correct": {
                n: sum(r["choice"] == r["gold"] for r in values)
                for n, values in responses.items()
            },
            "answers": sha(DEST / k / "answers.json"),
        }
    measured = timing(
        model,
        tokenizer,
        states["separate"],
        data["pooled"],
        pairs["pooled"]["separate"],
    )
    summary = {
        "plan": manifest,
        "zero_exact": zero_exact,
        "results": result,
        "timing": measured,
    }
    save(DEST / "summary.json", summary)
    print(
        result, measured["median_seconds"], measured["median_paired_ratio"], flush=True
    )


if __name__ == "__main__":
    main()
