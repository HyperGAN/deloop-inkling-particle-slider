"""End-to-end toy proof: after a brief distillation, the strength sweep
pulls the T=1 student measurably toward the T=3 teacher."""
import torch

from deloop_inkling.config import DeloopConfig
from deloop_inkling.eval import evaluate
from deloop_inkling.model import make_batches
from deloop_inkling.train import run_training


def test_strength_sweep_pulls_toward_teacher():
    cfg = DeloopConfig(steps=40, n_prompts=12, seq_len=16, lr=3e-2, hidden_weight=3.0)
    batches = make_batches(cfg.seed, cfg.n_prompts, cfg.seq_len, 128)
    model, band, slider, history = run_training(cfg, batches=batches)

    first = history[0]["kl"] + history[0]["hidden_mse"]
    last = history[-1]["kl"] + history[-1]["hidden_mse"]
    assert last < first, f"training loss did not fall: {first} -> {last}"

    heldout = make_batches(cfg.seed + 999, cfg.heldout_prompts, cfg.seq_len, 128)
    results = evaluate(model, band, slider, heldout, cfg)
    rows = {row["strength"]: row for row in results["rows"]}
    assert rows[1.0]["kl_to_teacher"] < rows[0.0]["kl_to_teacher"]
    assert rows[1.0]["band_exit_mse"] < rows[0.0]["band_exit_mse"]
    assert rows[1.0]["band_exit_cosine"] > rows[0.0]["band_exit_cosine"]
    assert rows[1.0]["argmax_agreement"] >= rows[0.0]["argmax_agreement"]
