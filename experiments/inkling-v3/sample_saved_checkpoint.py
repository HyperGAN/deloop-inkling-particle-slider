"""Matched temperature-sampling replay on an already saved 200-step checkpoint."""

import json
from hashlib import sha256

import torch
from checkpoint_replies import PROMPTS

from deloop_inkling.native_inkling import set_passes, write_json
from deloop_inkling.train import load_checkpoint


@torch.no_grad()
def sample(rt, folder, step):
    if step <= 0 or step % 200 or not (folder / f"FULL-{step}.pt").is_file():
        raise ValueError("sample only a full 200-step checkpoint")
    path = folder / f"sampling-{step}.json"
    if path.exists():
        return
    raw = folder / f"RAW-{step}.pt"
    digest = sha256(raw.read_bytes()).hexdigest()
    if (
        digest
        != json.loads((folder / f"fidelity-{step}.json").read_text())["raw_sha256"]
    ):
        raise ValueError("checkpoint differs from evaluated weights")
    config = dict(
        step=step,
        raw_sha256=digest,
        seed_list=[18, 19, 20],
        temperature=0.7,
        top_p=0.9,
        top_k=0,
        max_new_tokens=24,
        prompts=list(PROMPTS),
    )
    partial = folder / f"sampling-{step}-partial.json"
    report = (
        json.loads(partial.read_text())
        if partial.exists()
        else dict(config=config, rows=[])
    )
    if report["config"] != config:
        raise ValueError("saved partial uses different sampling settings")
    observed = {(row["prompt"], row["seed"], row["mode"]) for row in report["rows"]}
    slider, _ = load_checkpoint(raw, tower=rt.model.model)
    try:
        with torch.random.fork_rng(devices=[rt.device]), torch.cuda.device(rt.device):
            for prompt in PROMPTS:
                ids = rt.tensor(rt.encode(prompt))
                for seed in config["seed_list"]:
                    for mode, depth, gain in (
                        ("plain_t1", 1, 0.0),
                        ("slider_t1", 1, 1.0),
                        ("teacher_t3", 3, 0.0),
                    ):
                        if (prompt, seed, mode) in observed:
                            continue
                        torch.random.default_generator.manual_seed(seed)
                        torch.cuda.manual_seed(seed)
                        set_passes(rt.model, depth)
                        with slider.scaled(gain):
                            result = rt.model.generate(
                                input_ids=ids,
                                attention_mask=torch.ones_like(ids),
                                max_new_tokens=24,
                                do_sample=True,
                                top_k=0,
                                temperature=0.7,
                                top_p=0.9,
                                use_cache=True,
                                eos_token_id=rt.model.config.eos_token_id,
                                pad_token_id=rt.model.config.pad_token_id,
                            )
                        ids_new = result[0, ids.shape[1] :].tolist()
                        report["rows"].append(
                            dict(
                                prompt=prompt,
                                seed=seed,
                                mode=mode,
                                token_ids=ids_new,
                                raw_text=rt.tokenizer.decode(
                                    ids_new, skip_special_tokens=False
                                ),
                                text=rt.tokenizer.decode(
                                    ids_new, skip_special_tokens=True
                                ),
                                stop="eos"
                                if ids_new
                                and ids_new[-1] == rt.model.config.eos_token_id
                                else "length",
                            )
                        )
                        write_json(partial, report)
        if len(report["rows"]) != 27:
            raise ValueError("incomplete matched sampling panel")
        write_json(path, report)
    finally:
        slider.close()
        set_passes(rt.model, 1)
