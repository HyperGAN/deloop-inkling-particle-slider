"""Delta harvesting: capture what the loop actually adds.

For each calibration batch we run the wrapped model twice -- once at the
student depth (T=1) and once at the teacher depth (T=3) -- and record the
hidden states at the loop-band exit.  The difference

    delta = h(T=3) - h(T=1)

is *the loop gain*: the object the particle slider exists to reproduce at
T=1.  The harvest report (norms, relative size, per-layer-band statistics)
is the first diagnostic of any deloop run: if ``||delta|| / ||h(T=1)||`` is
~0 there is nothing to deloop, and if it is huge a rank-8 slider will not
hold it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import DeloopConfig
from .looped import capture_band_exit, find_band, set_passes
from .model import build_tiny_model, load_declared, make_batches


@torch.no_grad()
def capture_band_exit_for(model, band, batches, passes: int) -> torch.Tensor:
    """Band-exit hidden states for every batch at the given depth.

    Returns a tensor of shape ``(n_batches, seq_len, width)`` (batches are
    run one at a time and concatenated).
    """
    set_passes(model, passes)
    model.eval()
    rows = []
    with capture_band_exit(band) as captured:
        for ids in batches:
            captured.clear()
            model(input_ids=ids.unsqueeze(0), use_cache=False)
            rows.append(captured[-1][0].float().cpu())
    return torch.stack(rows)


def harvest_pair(model, band, batches, teacher_passes: int = 3, student_passes: int = 1) -> dict:
    """Capture T=student and T=teacher band exits and their difference."""
    h_student = capture_band_exit_for(model, band, batches, student_passes)
    h_teacher = capture_band_exit_for(model, band, batches, teacher_passes)
    delta = h_teacher - h_student
    stats = {
        "shape": list(delta.shape),
        "delta_norm_mean": float(delta.norm(dim=-1).mean()),
        "student_norm_mean": float(h_student.norm(dim=-1).mean()),
        "relative_delta": float(delta.norm(dim=-1).mean() / h_student.norm(dim=-1).mean()),
        "delta_cosine_to_student": float(
            torch.nn.functional.cosine_similarity(
                delta.reshape(-1, delta.shape[-1]), h_student.reshape(-1, h_student.shape[-1])
            ).mean()
        ),
    }
    return {"h_student": h_student, "h_teacher": h_teacher, "delta": delta, "stats": stats}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Harvest T=1 vs T=3 band-exit deltas")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True, help="output .pt path for the harvest artifact")
    args = parser.parse_args(argv)

    cfg = DeloopConfig.from_json(args.config)
    if cfg.model == "tiny":
        model = build_tiny_model(seed=cfg.seed)
        vocab = model.config.vocab_size
    else:
        model = load_declared(cfg.model, cfg.revision)
        vocab = model.config.vocab_size
    from .looped import wrap_decoder

    band = wrap_decoder(model, cfg.core_start, cfg.core_end)
    batches = make_batches(cfg.seed, cfg.n_prompts, cfg.seq_len, vocab)
    result = harvest_pair(model, band, batches, cfg.teacher_passes, cfg.student_passes)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"h_student": result["h_student"], "h_teacher": result["h_teacher"],
         "delta": result["delta"], "stats": result["stats"], "config": cfg.as_dict()},
        out,
    )
    print(json.dumps(result["stats"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
