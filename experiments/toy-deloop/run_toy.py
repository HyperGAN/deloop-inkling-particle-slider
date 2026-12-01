"""Toy end-to-end deloop run: harvest -> distil -> evaluate -> checkpoint.

Hermetic and CPU-only: a tiny random Llama, pseudo-prompt token ids, a few
dozen optimisation steps.  This proves the machinery works end to end; it
is not a result about any real model.

Usage (from the repository root, in the project venv):

    python experiments/toy-deloop/run_toy.py --out runs/toy
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch  # noqa: E402

from deloop_inkling.config import DeloopConfig  # noqa: E402
from deloop_inkling.eval import evaluate, format_markdown  # noqa: E402
from deloop_inkling.harvest import harvest_pair  # noqa: E402
from deloop_inkling.looped import find_band, wrap_decoder  # noqa: E402
from deloop_inkling.model import build_tiny_model, make_batches  # noqa: E402
from deloop_inkling.train import run_training, save_checkpoint  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Toy end-to-end deloop run")
    parser.add_argument("--config", default=str(Path(__file__).parents[2] / "configs" / "toy.json"))
    parser.add_argument("--out", default="runs/toy")
    args = parser.parse_args(argv)

    cfg = DeloopConfig.from_json(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Harvest: what does the loop add at the band exit?
    probe = build_tiny_model(seed=cfg.seed)
    probe_band = wrap_decoder(probe, cfg.core_start, cfg.core_end)
    batches = make_batches(cfg.seed, cfg.n_prompts, cfg.seq_len, probe.config.vocab_size)
    harvest = harvest_pair(probe, probe_band, batches, cfg.teacher_passes, cfg.student_passes)
    print("harvest:", json.dumps(harvest["stats"], indent=2))
    del probe, probe_band

    # 2. Distil: train the slider so T=1 + slider matches T=3.
    model, band, slider, history = run_training(cfg, batches=batches)
    print(f"train: step 1 {history[0]}")
    print(f"train: step {len(history)} {history[-1]}")

    # 3. Evaluate on held-out batches, sweeping strength 0 -> 1.
    heldout = make_batches(
        cfg.seed + 999, cfg.heldout_prompts, cfg.seq_len, model.config.vocab_size
    )
    results = evaluate(model, band, slider, heldout, cfg)
    table = format_markdown(results)
    print(table)

    # 4. Checkpoint the trained slider.
    checkpoint = save_checkpoint(
        slider, out / "deloop-slider.pt", run_metadata={"config": cfg.as_dict(), "toy": True}
    )
    (out / "results.json").write_text(
        json.dumps(
            {"harvest": harvest["stats"], "history": history, "eval": results}, indent=2
        )
    )
    (out / "results.md").write_text(
        "# Toy deloop run\n\n" + table + "\n\nHarvest: `" + json.dumps(harvest["stats"]) + "`\n"
    )
    print(f"checkpoint: {checkpoint}")
    print(f"results: {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
