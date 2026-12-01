"""Evaluation: T=1 vs T=1 + slider (strength sweep) vs the T=3 teacher.

Every number is a distance *to the teacher*, measured on held-out batches
the training never saw:

- ``kl_to_teacher``   -- mean KL(teacher || student) over positions.
- ``band_exit_mse``   -- MSE between student and teacher band-exit hiddens.
- ``band_exit_cosine``-- mean cosine similarity of the same pair.
- ``argmax_agreement``-- fraction of positions where the student's greedy
  next-token choice equals the teacher's.

A working deloop shows the sweep pulling every metric toward the teacher
as strength goes 0 -> 1, with strength 0 reproducing the plain T=1 row
exactly (bit-exact bypass).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import DeloopConfig
from .looped import capture_band_exit, set_passes
from .model import make_batches
from .train import build_student, load_checkpoint, teacher_outputs


@torch.no_grad()
def evaluate(model, band, slider, batches, cfg: DeloopConfig) -> dict:
    teacher_logits, teacher_exits = teacher_outputs(
        model, band, slider, batches, cfg.teacher_passes
    )
    rows = []
    for strength in cfg.strengths:
        set_passes(model, cfg.student_passes)
        kls, mses, cosines, agreements = [], [], [], []
        with slider.scaled(strength):
            with capture_band_exit(band) as captured:
                for ids, t_logits, t_exit in zip(batches, teacher_logits, teacher_exits):
                    captured.clear()
                    logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits[0].float()
                    # The capture hook fires after the slider hook (registered
                    # later), so this is the post-slider band exit.
                    s_exit = captured[-1][0].float()
                    kls.append(
                        float(
                            F.kl_div(
                                F.log_softmax(logits, dim=-1),
                                F.softmax(t_logits, dim=-1),
                                reduction="batchmean",
                            )
                        )
                    )
                    mses.append(float(F.mse_loss(s_exit, t_exit)))
                    cosines.append(
                        float(
                            F.cosine_similarity(
                                s_exit.reshape(-1, s_exit.shape[-1]),
                                t_exit.reshape(-1, t_exit.shape[-1]),
                            ).mean()
                        )
                    )
                    agreements.append(
                        float((logits.argmax(-1) == t_logits.argmax(-1)).float().mean())
                    )
        rows.append(
            {
                "strength": strength,
                "kl_to_teacher": sum(kls) / len(kls),
                "band_exit_mse": sum(mses) / len(mses),
                "band_exit_cosine": sum(cosines) / len(cosines),
                "argmax_agreement": sum(agreements) / len(agreements),
            }
        )
    return {"teacher_passes": cfg.teacher_passes, "student_passes": cfg.student_passes, "rows": rows}


def format_markdown(results: dict) -> str:
    lines = [
        f"| mode | KL to T={results['teacher_passes']} | band-exit MSE | band-exit cosine | argmax agreement |",
        "|---|---|---|---|---|",
        f"| T={results['teacher_passes']} teacher | 0 | 0 | 1 | 1 |",
    ]
    for row in results["rows"]:
        mode = "T=1 (slider off)" if row["strength"] == 0 else f"T=1 + slider @ {row['strength']:g}"
        lines.append(
            f"| {mode} | {row['kl_to_teacher']:.4f} | {row['band_exit_mse']:.4f} "
            f"| {row['band_exit_cosine']:.4f} | {row['argmax_agreement']:.4f} |"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a deloop slider against its teacher")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", help="slider checkpoint; omit for a fresh (zero) slider")
    parser.add_argument("--out", help="write results JSON here")
    args = parser.parse_args(argv)

    cfg = DeloopConfig.from_json(args.config)
    model, band, slider = build_student(cfg)
    if args.checkpoint:
        trained, _ = load_checkpoint(args.checkpoint)
        slider.load_state_dict(trained.state_dict())
    batches = make_batches(
        cfg.seed + 999, cfg.heldout_prompts, cfg.seq_len, model.config.vocab_size
    )
    results = evaluate(model, band, slider, batches, cfg)
    print(format_markdown(results))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
