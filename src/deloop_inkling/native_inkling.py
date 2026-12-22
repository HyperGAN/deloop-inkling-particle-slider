"""Distil the native Inkling v3 loop into shared-bank q/o attention adapters."""
import argparse
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .slider import DeloopSlider


MASTER = "88e78b0126722a99dcecf26dd7b6cf242860d415f4f74b651e57b18d6abf3b88"
BAND = range(6, 18)
STRENGTHS = (0., .25, .5, .75, 1.)


def set_passes(model, passes):
    model.model.config.loop_num_passes = passes
    outer = getattr(model.config, "text_config", None)
    if outer is not None:
        outer.loop_num_passes = passes


@contextmanager
def capture(model):
    """Retain each layer's last firing, and check the native pass counts."""
    values, counts = {}, {}
    with ExitStack() as hooks:
        for i in BAND:
            def record(module, args, output, i=i):
                values[i] = output[0] if isinstance(output, tuple) else output
                counts[i] = counts.get(i, 0) + 1
            hooks.enter_context(model.model.layers[i].register_forward_hook(record))
        yield values, counts


def forward(model, ids, passes):
    set_passes(model, passes)
    with capture(model) as (states, counts):
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
    if counts != dict.fromkeys(BAND, passes):
        raise RuntimeError(f"unexpected band firings {counts}")
    return logits, states


def differences(logits, states, target):
    teacher_logits, teacher_states = target
    teacher = teacher_logits.to(logits.device).float()
    kl = F.kl_div(logits.log_softmax(-1), teacher.softmax(-1), reduction="batchmean")
    mses = [F.mse_loss(states[i].float(), t.to(states[i].device).float()).to(logits.device)
            for i, t in zip(BAND, teacher_states, strict=True)]
    return kl, torch.stack(mses)


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def save(path, value):
    pending = path.with_suffix(".tmp")
    torch.save(value, pending)
    pending.replace(path)


_interim_metrics = ContextVar("inkling_interim_metrics", default=None)


@contextmanager
def interim_metrics(evaluator):
    """Optionally batch live readings. Full sweeps and bypass checks stay serial."""
    token = _interim_metrics.set(evaluator)
    try:
        yield
    finally:
        _interim_metrics.reset(token)


@torch.no_grad()
def sweep(model, slider, samples, targets, strengths=STRENGTHS):
    evaluator = _interim_metrics.get()
    if evaluator is not None and strengths == (1.0,):
        value = evaluator(model, slider, samples, targets)
        if value is not None:
            return [value]
    rows = []
    for strength in strengths:
        scores = []
        with slider.scaled(strength):
            for ids, target in zip(samples, targets, strict=True):
                logits, states = forward(model, ids, 1)
                kl, mses = differences(logits, states, target)
                teacher = target[1][-1].to(states[17].device).float()
                cosine = F.cosine_similarity(states[17].float(), teacher, dim=-1).mean()
                agreement = (logits.argmax(-1) == target[0].to(logits.device).argmax(-1)).float().mean()
                scores.append([kl.item(), cosine.item(), agreement.item(), *mses.tolist()])
        kl, cosine, agreement, *mses = torch.tensor(scores, dtype=torch.float64).mean(0).tolist()
        rows.append(dict(strength=strength, kl_to_teacher=kl, band_exit_mse=mses[-1],
                         band_exit_cosine=cosine, argmax_agreement=agreement,
                         mean_band_mse=sum(mses) / len(mses), layer_exit_mse=dict(zip(BAND, mses))))
    return rows


@torch.no_grad()
def generations(model, tokenizer, prompts, slider):
    rows = []
    for prompt in prompts:
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
        row = {"prompt": prompt}
        for key, passes, strength in (("plain", 1, 0.), ("teacher", 3, 0.),
                                      ("half", 1, .5), ("full", 1, 1.)):
            set_passes(model, passes)
            with slider.scaled(strength):
                result = model.generate(ids, max_new_tokens=32, do_sample=False)
            row[key] = tokenizer.decode(result[0], skip_special_tokens=True)
        rows.append(row)
    return rows


def check_identity(model, slider, probe, plain, fresh):
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("base model contains a trainable parameter")
    if not all(p.requires_grad for p in slider.parameters()):
        raise RuntimeError("frozen adapter parameter")
    with torch.no_grad():
        for strength in ([0., 1.] if fresh else [0.]):
            with slider.scaled(strength):
                logits, _ = forward(model, probe, 1)
                if not torch.equal(logits, plain):
                    raise RuntimeError(f"logits differ at identity strength {strength}")
        if fresh and any(torch.count_nonzero(p.lora_up.weight) for p in slider.projections.values()):
            raise RuntimeError("fresh up-projection is nonzero")


def train(model, slider, train_ids, targets, output, metadata, plain):
    optimizer = torch.optim.AdamW(slider.parameters(), lr=metadata["lr"])
    path = output / "resume.pt"
    history, completed = [], 0
    if path.exists():
        previous = torch.load(path, map_location="cpu", weights_only=True)
        if previous["metadata"] != metadata:
            raise RuntimeError("resume configuration differs")
        slider.load_state_dict(previous["slider"])
        optimizer.load_state_dict(previous["optimizer"])
        history, completed = previous["history"], previous["completed"]
    budget = metadata["steps"]
    with slider.scaled(1.):
        for index in range(completed, budget):
            i = index % len(train_ids)
            optimizer.zero_grad(set_to_none=True)
            logits, states = forward(model, train_ids[i], 1)
            kl, mses = differences(logits, states, targets[i])
            hidden = mses[-1] + mses.mean()
            loss = kl + metadata["hidden_weight"] * hidden
            if not loss.detach().isfinite():
                raise FloatingPointError(f"nonfinite loss before step {index + 1}")
            loss.backward()
            if index == 0 and any(p.grad is None for p in slider.parameters()):
                raise RuntimeError("an adapter parameter is disconnected")
            norm = torch.nn.utils.clip_grad_norm_(list(slider.parameters()), float("inf"),
                                                   error_if_nonfinite=True)
            optimizer.step()
            history.append([index + 1, kl.item(), mses.mean().item(), mses[-1].item(), norm.item()])
            del loss, logits, states, hidden, kl, mses
            if (index + 1) % len(train_ids) == 0 or (index + 1) % (budget // 4) == 0:
                save(path, dict(metadata=metadata, slider=slider.state_dict(),
                                optimizer=optimizer.state_dict(), history=history, completed=index + 1))
            if (index + 1) % (budget // 4) == 0:
                avg = torch.tensor(history[-56:]).mean(0)
                print(f"{index+1}/{budget}: KL {avg[1]:.4f}, mean layer MSE {avg[2]:.3f}, "
                      f"exit MSE {avg[3]:.3f}", flush=True)
    check_identity(model, slider, train_ids[0], plain, False)
    save(output / "deloop-slider.pt", dict(slider=slider.state_dict(), run=metadata))
    write_json(output / "history.json", {"columns": ["step", "kl", "layer_mse_mean", "exit_mse", "grad_norm"],
                                         "rows": history})


def load_native_model(directory):
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    shard = directory / "model-00001-of-00001.safetensors"
    with shard.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != MASTER:
        raise RuntimeError("Inkling merged v3 checksum mismatch")
    print(f"Verified merged weights {digest}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    caps = {}
    for i, max_gib in enumerate((33, 35)):
        free, total = torch.cuda.mem_get_info(i)
        cap = min(max_gib * 2**30, free - 1024**3)
        torch.cuda.set_per_process_memory_fraction(cap / total, i)
        caps[i] = cap
    model = Inkling2LoopForCausalLM.from_pretrained(
        directory, dtype=torch.bfloat16, device_map="auto", max_memory=caps,
        attn_implementation="eager", local_files_only=True,
    ).eval().requires_grad_(False)
    config = model.model.config
    if ((len(model.model.layers), config.loop_layer_index_start, config.loop_layer_index_end)
            != (24, 6, 18) or any(p.device.type != "cuda" for p in model.parameters())):
        raise RuntimeError("expected the GPU-resident 24-layer Inkling tower with loop [6,18)")
    return model, tokenizer


def attach_exit_baseline(model, directory):
    legacy = DeloopSlider(model.model.config.hidden_size).float().to(next(model.model.layers[17].parameters()).device)
    project = legacy.projection.forward
    legacy.projection.forward = lambda x: project(x.float()).to(x.dtype)
    legacy.load_state_dict(torch.load(directory / "deloop-slider.pt", map_location="cpu",
                                      weights_only=True)["slider"])
    legacy.attach(model.model.layers[17])
    return legacy


def main(argv=None):
    from deloop_inkling.attention import Slider
    from .train import load_checkpoint
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--scope", choices=["band", "all"], nargs="+", default=["all"])
    ap.add_argument("--eval-only", action="store_true", help="replay the saved RAW without optimizer state")
    ap.add_argument("--lr", type=float, default=.001)
    ap.add_argument("--suffix", help="override the rate suffix in the run directory name")
    args = ap.parse_args(argv)
    model, tokenizer = load_native_model(args.model)
    prompts = json.loads(args.prompts.read_text())
    ids = {split: [tokenizer(p, return_tensors="pt").input_ids.to(model.device) for p in prompts[split]]
           for split in ("train", "heldout")}
    if (len(ids["train"]), len(ids["heldout"])) != (56, 16):
        raise ValueError("expected original run 1 split")
    targets = {}
    with torch.no_grad():
        plain = forward(model, ids["train"][0], 1)[0].clone()
        for split, batches in ids.items():
            targets[split] = []
            for batch in batches:
                logits, states = forward(model, batch, 3)
                targets[split].append((logits.cpu(), [states[i].cpu() for i in BAND]))
    print("Captured third-pass teacher states for all 72 prompts", flush=True)
    legacy = attach_exit_baseline(model, args.baseline)
    try:
        baseline = sweep(model, legacy, ids["heldout"], targets["heldout"])
        baseline_generations = generations(model, tokenizer, prompts["generation"], legacy)
    finally:
        legacy.close()
    original = json.loads((args.baseline / "eval_post.json").read_text())["rows"]
    for recorded, replay in zip(original, baseline, strict=True):
        for key, value in recorded.items():
            if abs(value - replay[key]) > 1e-5:
                raise RuntimeError(f"baseline replay discrepancy at {key}: {value} vs {replay[key]}")
    print("Exit-only baseline sweep reproduced", flush=True)
    suffix = args.suffix
    if suffix is None:
        suffix = "" if args.lr == .01 else "-lr" + format(args.lr, "g").replace(".", "p")
    for scope in args.scope:
        output = args.runs / f"inkling-unbound-v3-deloop-{scope}-qo{suffix}"
        output.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(17)
        slider = Slider(model.model, BAND if scope == "band" else None)
        try:
            metadata = dict(weights_sha256=MASTER, teacher_passes=3, student_passes=1,
                            targets=slider.names, n_particles=128, particle_dim=4, rank=8, alpha=8.,
                            parameters=sum(p.numel() for p in slider.parameters()), lr=args.lr,
                            seed=17, steps=1680, ema_decay=None, hidden_weight=3.,
                            loss="KL + 3 * (mean band layer MSE + layer 17 MSE)", temperature=1.,
                            prompt_sha256=hashlib.sha256(args.prompts.read_bytes()).hexdigest())
            check_identity(model, slider, ids["train"][0], plain, True)
            print(f"Training {scope} q/o, {metadata['parameters']} parameters, identities passed", flush=True)
            write_json(output / "baseline_replay.json", baseline)
            write_json(output / "baseline_generations.json", baseline_generations)
            if not args.eval_only and not (output / "deloop-slider.pt").exists():
                train(model, slider, ids["train"], targets["train"], output, metadata, plain)
            # Verify the deliverable through a clean attachment and strict reload.
            slider.close()
            slider = Slider(model.model, BAND if scope == "band" else None)
            check_identity(model, slider, ids["train"][0], plain, True)
            slider.close()
            slider, recorded = load_checkpoint(output / "deloop-slider.pt", tower=model.model)
            if recorded != metadata:
                raise ValueError("saved adapter configuration or prompt split differs")
            check_identity(model, slider, ids["train"][0], plain, False)
            write_json(output / "eval_post.json", sweep(model, slider, ids["heldout"], targets["heldout"]))
            write_json(output / "generations.json", generations(model, tokenizer, prompts["generation"], slider))
            write_json(output / "run.json", dict(**metadata, completed=1680, pre_identity=True,
                                                  post_identity=True, reload_verified=True))
            print(f"Completed {output}", flush=True)
        finally:
            slider.close()


if __name__ == "__main__":
    main()
