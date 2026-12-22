"""Measure held-out KL and all 12 layer errors on saved EMPF RAW checkpoints."""

import hashlib
from itertools import chain

import torch
from empf_shortcut import BAND
from run_empf import OUT, PROMPTS, guard, read, runtime

from deloop_inkling.latent_selection import ARMS
from deloop_inkling.native_inkling import forward, sweep, write_json
from deloop_inkling.train import load_checkpoint


@torch.no_grad()
def measure(rt=None, root=OUT, max_step=None, arms=ARMS, prompts_path=PROMPTS):
    def pending():
        files = chain.from_iterable((root / arm).glob("RAW-*.pt") for arm in arms)
        result = []
        for raw in sorted(files):
            if max_step is not None and int(raw.stem[4:]) > max_step:
                continue
            side = raw.with_name("fidelity-" + raw.stem[4:] + ".json")
            if not side.exists() or (
                raw.stem == "RAW-112" and "strength_sweep" not in read(side)
            ):
                result.append(raw)
        return result

    if not pending():
        return
    if rt is None:
        rt = runtime()
    ids = [
        rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
        for p in read(prompts_path)["heldout"]
    ]
    targets = []
    for prompt in ids:
        logits, states = forward(rt.model, prompt, 3)
        targets.append((logits.cpu(), [states[i].cpu() for i in BAND]))
    baseline = forward(rt.model, ids[0], 1)[0]
    while todo := pending():
        for raw in todo:
            guard(rt.device)
            slider, meta = load_checkpoint(raw, tower=rt.model.model)
            try:
                if meta.get("pg_version") != "0.12.0":
                    raise ValueError("expected real ParticleGAN RAW")
                with slider.scaled(0.0):
                    if not torch.equal(forward(rt.model, ids[0], 1)[0], baseline):
                        raise RuntimeError("reloaded off logits changed")
                # The measured off control is common to all arms.
                if not (root / "fidelity-off.json").exists():
                    off = sweep(rt.model, slider, ids, targets, strengths=(0.0,))[0]
                    write_json(root / "fidelity-off.json", off)
                side = raw.with_name("fidelity-" + raw.stem[4:] + ".json")
                on = (
                    read(side)["metrics"]
                    if side.exists()
                    else sweep(rt.model, slider, ids, targets, strengths=(1.0,))[0]
                )
                extra = {}
                if meta["steps"] == 112:
                    extra["strength_sweep"] = [
                        read(root / "fidelity-off.json"),
                        *sweep(
                            rt.model, slider, ids, targets, strengths=(0.25, 0.5, 0.75)
                        ),
                        on,
                    ]
                write_json(
                    side,
                    dict(
                        step=meta["steps"],
                        raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                        prompt_sha256=hashlib.sha256(
                            prompts_path.read_bytes()
                        ).hexdigest(),
                        prompts=len(ids),
                        kl_direction="KL(teacher T3 || student T1)",
                        metrics=on,
                        **extra,
                    ),
                )
                print(
                    raw.parent.name,
                    meta["steps"],
                    "KL",
                    round(on["kl_to_teacher"], 4),
                    "MSE",
                    round(on["band_exit_mse"], 4),
                    flush=True,
                )
            finally:
                slider.close()


if __name__ == "__main__":
    measure()
