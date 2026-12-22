"""Score frozen Inkling configurations and inference-time slider loops on 24 ARC questions."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from deloop_inkling.native_inkling import (
    BAND, attach_exit_baseline, differences, forward, load_native_model, set_passes, write_json,
)
from deloop_inkling.train import load_checkpoint


LABELS = "ABCD"


def read_panel(parquet):
    manifest = json.loads(Path(__file__).with_name("arc-challenge-24.json").read_text())
    if hashlib.sha256(parquet.read_bytes()).hexdigest() != manifest["file_sha256"]:
        raise ValueError("ARC-Challenge test file differs from the frozen revision")
    # The retained HF environment loads a separate Arrow runtime. Decode the
    # small public parquet outside the CUDA model process.
    decode = ("import json,sys; import pyarrow.parquet as pq; "
              "print(json.dumps(pq.ParquetFile(sys.argv[1]).read(use_threads=False).to_pylist()))")
    rows = json.loads(subprocess.check_output([sys.executable, "-c", decode, str(parquet)]))
    eligible = [r for r in rows if len(r["choices"]["text"]) == 4 and r["answerKey"] in r["choices"]["label"]]
    ordered = sorted(eligible, key=lambda r: hashlib.sha256(("inkling-arc-24-v1:" + r["id"]).encode()).digest())
    selected = ordered[:24]
    if [r["id"] for r in selected] != manifest["ids"]:
        raise ValueError("question IDs differ from the frozen panel")
    return manifest, selected


def encode(tokenizer, row):
    options = [f"{label}. {answer}" for label, answer in zip(LABELS, row["choices"]["text"], strict=True)]
    question = "Choose the correct answer. Reply with one letter (A, B, C, or D).\n\n" + row["question"]
    user = question + "\n" + "\n".join(options)
    prompt = tokenizer.apply_chat_template([dict(role="user", content=user)], reasoning_effort="none",
                                           add_generation_prompt=True, tokenize=False)
    prompt += "<|message_model|><|content_text|>Answer:"
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    next_ids = []
    for label in LABELS:
        candidate = tokenizer.encode(prompt + " " + label, add_special_tokens=False)
        if candidate[:-1] != ids:
            raise ValueError(f"answer {label} is not a single-token extension of this prompt")
        next_ids.append(candidate[-1])
    return torch.tensor([ids]), next_ids


def strength(directory):
    sweep = json.loads((directory / "eval_post.json").read_text())
    rows = sweep["rows"] if isinstance(sweep, dict) else sweep
    return min((r for r in rows if r["strength"] > 0), key=lambda r: (r["kl_to_teacher"], r["strength"]))["strength"]


@contextmanager
def repeat_bridges(slider, layers, passes):
    """Keep each native host, down and up single-pass. Iterate its square routed bridge."""
    calls = {}
    with ExitStack() as restore:
        for name, projection in slider.projections.items():
            if name == "loop_exit_memory":
                # The native controller still receives one causal prediction.
                continue
            index = int(name.split("_")[1])
            if index not in layers:
                continue
            if hasattr(projection, "bridge"):
                owner, method = projection.bridge, "forward"
            else:
                # Repeat the individual router and shared mixer together.
                # Wrapping the shared net would also affect unselected hosts.
                owner, method = projection, "routed"
            original = getattr(owner, method)
            calls[name] = 0

            def recurrent(features, particles, *, native=original, key=name):
                for _ in range(passes):
                    features = native(features, particles)
                    calls[key] += 1
                return features

            if method in vars(owner):
                restore.callback(setattr, owner, method, original)
            else:
                restore.callback(delattr, owner, method)
            setattr(owner, method, recurrent)
        yield calls


def decoder_counts(model, stack):
    counts = [0] * len(model.model.layers)
    for index, layer in enumerate(model.model.layers):
        def count(module, args, output, i=index):
            counts[i] += 1
        stack.enter_context(layer.register_forward_hook(count))
    return counts


@torch.no_grad()
def evaluate(args):
    manifest, rows = read_panel(args.parquet)
    baseline = args.runs / "inkling-unbound-v3-deloop"
    band = args.runs / "inkling-unbound-v3-deloop-band-qo-lr0p001"
    all_layers = args.runs / "inkling-unbound-v3-deloop-all-qo-lr0p001"
    configs = {
        "plain_t1": (1, None, ()), "teacher_t3": (3, None, ()),
        "exit_t1": (1, baseline, ()), "band_t1": (1, band, ()), "all_t1": (1, all_layers, ()),
        "band_t1_loop_band_bridges": (1, band, BAND),
        "all_t1_loop_band_bridges": (1, all_layers, BAND),
        "all_t1_loop_all_bridges": (1, all_layers, range(24)),
    }
    # Recurrent and one-shot modes of each RAW use the same preselected gain.
    gains = {k: strength(d) if d else 0. for k, (_, d, _) in configs.items()}
    model, tokenizer = load_native_model(args.model)
    probes = json.loads(Path(__file__).with_name("prompts.json").read_text())["heldout"]
    probe_ids = [tokenizer(p, return_tensors="pt").input_ids.to(model.device) for p in probes]
    teacher_targets = []
    for ids in probe_ids:
        logits, states = forward(model, ids, 3)
        teacher_targets.append((logits.cpu(), [states[i].cpu() for i in BAND]))
    del logits, states
    inputs = [encode(tokenizer, r) for r in rows]
    items = [dict(id=r["id"], gold=LABELS[r["choices"]["label"].index(r["answerKey"])], modes={}) for r in rows]
    summary = {}
    plain_probe = None
    for key, (passes, directory, repeated_layers) in configs.items():
        slider = None
        if key == "exit_t1":
            slider = attach_exit_baseline(model, directory)
        elif directory:
            slider, _ = load_checkpoint(directory / "deloop-slider.pt", tower=model.model)
        with ExitStack() as active:
            if slider:
                active.callback(slider.close)
            set_passes(model, passes)
            calls = active.enter_context(repeat_bridges(slider, repeated_layers, 3)) if repeated_layers else {}
            # Directly check zero strength even with the recurrence installed.
            if repeated_layers:
                if plain_probe is None:
                    raise RuntimeError("evaluate the plain one-pass control before the repeated branches")
                with slider.scaled(0.):
                    bypass = model(input_ids=inputs[0][0].to(model.device), use_cache=False,
                                   logits_to_keep=1).logits[0, -1]
                if not torch.equal(bypass, plain_probe) or any(calls.values()):
                    raise RuntimeError("recurrent branches changed or executed at zero strength")
            active.enter_context(slider.scaled(gains[key]) if slider else nullcontext())
            durations = []
            for index, (item, (ids, indices)) in enumerate(zip(items, inputs, strict=True)):
                with ExitStack() as observation:
                    if index == 0:
                        firings = decoder_counts(model, observation)
                    for device in range(torch.cuda.device_count()):
                        torch.cuda.synchronize(device)
                    start = time.perf_counter()
                    logits = model(input_ids=ids.to(model.device), use_cache=False, logits_to_keep=1).logits[0, -1]
                    for device in range(torch.cuda.device_count()):
                        torch.cuda.synchronize(device)
                    durations.append(time.perf_counter()-start)
                    if index == 0:
                        if firings != [passes if i in BAND else 1 for i in range(24)]:
                            raise RuntimeError("unexpected number of native decoder passes")
                        if any(count != 3 for count in calls.values()):
                            raise RuntimeError("unexpected number of routed bridge iterations")
                        if key == "plain_t1":
                            plain_probe = logits.clone()
                scores = logits[indices].float()
                if not scores.isfinite().all():
                    raise FloatingPointError("nonfinite answer scores")
                prediction = LABELS[scores.argmax().item()]
                item["modes"][key] = dict(choice=prediction, correct=prediction == item["gold"],
                                          logits=dict(zip(LABELS, scores.tolist(), strict=True)))
            fidelity = []
            for ids, target in zip(probe_ids, teacher_targets, strict=True):
                logits, states = forward(model, ids, passes)
                kl, mses = differences(logits, states, target)
                agreement = (logits.argmax(-1) == target[0].to(logits.device).argmax(-1)).float().mean()
                fidelity.append([kl.item(), mses[-1].item(), agreement.item()])
            kl, mse, agreement = torch.tensor(fidelity, dtype=torch.float64).mean(0).tolist()
        correct = sum(item["modes"][key]["correct"] for item in items)
        summary[key] = dict(passes=passes, strength=gains[key], correct=correct, total=len(items),
                            accuracy=correct/len(items), verified_decoder_firings=sum(firings),
                            recurrent_hosts=len(calls), routed_iterations=3 if calls else 1 if slider else 0,
                            prompt_forward_ms_mean=1000*sum(durations)/len(durations),
                            heldout_kl=kl, heldout_exit_mse=mse, heldout_argmax_agreement=agreement)
        print(f"{key} @ {gains[key]}: {correct}/{len(items)}, held-out KL {kl:.4f}", flush=True)
    for key in summary:
        summary[key]["plain_wrong_now_right"] = sum(not x["modes"]["plain_t1"]["correct"]
                                                    and x["modes"][key]["correct"] for x in items)
        summary[key]["plain_right_now_wrong"] = sum(x["modes"]["plain_t1"]["correct"]
                                                    and not x["modes"][key]["correct"] for x in items)
        summary[key]["teacher_choice_matches"] = sum(x["modes"][key]["choice"] == x["modes"]["teacher_t3"]["choice"]
                                                     for x in items)
    write_json(args.out, dict(manifest=manifest, summary=summary, items=items))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    evaluate(ap.parse_args())
