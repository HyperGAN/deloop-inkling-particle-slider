"""Distillation training: teach the T=1 + slider student to match T=3.

The base model is frozen throughout.  The only trainable object is the
particle slider at the loop-band exit.  Per calibration batch the loss is

    loss = kl_weight     * KL(teacher logits || student logits) * T^2
         + hidden_weight * MSE(student band exit, teacher band exit)

where the teacher is the *same weights* at ``teacher_passes`` depth with
the slider disabled, and the student is the same weights at one pass with
the slider enabled.  This module is the toy/CPU path: it runs the full
loop end to end at small scale.  The production run plan (pinned Particle
Sliders Core + ParticleGAN game, real weights, real hardware) is in the
README -- it is a plan, not something this module pretends to be.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import DeloopConfig
from .looped import capture_band_exit, find_band, set_passes, wrap_decoder
from .model import build_tiny_model, freeze, load_declared, make_batches
from .slider import DeloopSlider


def build_student(cfg: DeloopConfig):
    """Build (or load) the base model, wrap its core band, attach a slider."""
    if cfg.model == "tiny":
        model = build_tiny_model(seed=cfg.seed)
    else:
        model = load_declared(cfg.model, cfg.revision)
    band = wrap_decoder(model, cfg.core_start, cfg.core_end, passes=cfg.student_passes)
    freeze(model)
    width = int(model.config.hidden_size)
    slider = DeloopSlider(
        width,
        n_particles=cfg.n_particles,
        particle_dim=cfg.particle_dim,
        rank=cfg.rank,
        alpha=cfg.alpha,
    )
    slider.attach(band)
    return model, band, slider


def _forward(model, ids):
    return model(input_ids=ids.unsqueeze(0), use_cache=False).logits[0]


@torch.no_grad()
def teacher_outputs(model, band, slider, batches, teacher_passes: int):
    """Frozen teacher: same weights, deeper loop, slider disabled."""
    slider.enabled = False
    try:
        set_passes(model, teacher_passes)
        model.eval()
        logits, band_exits = [], []
        with capture_band_exit(band) as captured:
            for ids in batches:
                captured.clear()
                logits.append(_forward(model, ids).float())
                band_exits.append(captured[-1][0].float())
        return logits, band_exits
    finally:
        slider.enabled = True


def distill_step(model, band, slider, ids, teacher_logits, teacher_band_exit, cfg: DeloopConfig):
    """One optimisation step on one batch; returns the loss breakdown."""
    set_passes(model, cfg.student_passes)
    slider.capture = True
    logits = _forward(model, ids).float()
    student_band_exit = slider.last_output[0].float()
    temperature = cfg.temperature
    kl = F.kl_div(
        F.log_softmax(logits / temperature, dim=-1),
        F.softmax(teacher_logits / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature**2)
    hidden = F.mse_loss(student_band_exit, teacher_band_exit)
    loss = cfg.kl_weight * kl + cfg.hidden_weight * hidden
    return loss, {"kl": float(kl.detach()), "hidden_mse": float(hidden.detach())}


def run_training(cfg: DeloopConfig, batches=None):
    """Full toy training run.  Returns (model, band, slider, history)."""
    torch.manual_seed(cfg.seed)
    model, band, slider = build_student(cfg)
    if batches is None:
        batches = make_batches(cfg.seed, cfg.n_prompts, cfg.seq_len, model.config.vocab_size)
    teacher_logits, teacher_exits = teacher_outputs(
        model, band, slider, batches, cfg.teacher_passes
    )
    optimiser = torch.optim.AdamW(slider.parameters(), lr=cfg.lr)
    history = []
    for step in range(cfg.steps):
        totals = {"kl": 0.0, "hidden_mse": 0.0}
        for ids, t_logits, t_exit in zip(batches, teacher_logits, teacher_exits):
            optimiser.zero_grad()
            loss, parts = distill_step(model, band, slider, ids, t_logits, t_exit, cfg)
            loss.backward()
            optimiser.step()
            for key in totals:
                totals[key] += parts[key]
        history.append(
            {
                "step": step + 1,
                "kl": totals["kl"] / len(batches),
                "hidden_mse": totals["hidden_mse"] / len(batches),
            }
        )
    return model, band, slider, history


def save_checkpoint(slider: DeloopSlider, path, run_metadata: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "slider": slider.state_dict(),
            "metadata": slider.metadata(),
            "run": run_metadata or {},
        },
        path,
    )
    return path


def load_checkpoint(path, band=None, *, tower=None):
    """Reload an exit slider or bind a native q/o checkpoint to its frozen text tower."""
    packet = torch.load(path, map_location="cpu", weights_only=True)
    run = packet.get("run", {})
    if "targets" in run and "weights_sha256" in run:
        from deloop_inkling.attention import Slider, attention_targets
        from .native_inkling import BAND, MASTER

        if tower is None or band is not None:
            raise ValueError("pass the verified Inkling text tower with tower= for q/o checkpoints")
        if run["weights_sha256"] != MASTER or len(tower.layers) != 24:
            raise ValueError("the checkpoint requires the 24-layer Unbound v3 text tower")
        formulation = run.get("formulation")
        if isinstance(formulation, dict) and formulation.get("formulation") == "inkling-joint2-independent-controllers-v1":
            from .controller_joint2 import load_controller_packet

            return load_controller_packet(packet, tower)
        if isinstance(formulation, dict) and formulation.get("formulation") == "inkling-joint2-r16-history11-exit17-v1":
            from .history_joint2 import load_history_packet

            return load_history_packet(packet, tower)
        if isinstance(formulation, dict) and formulation.get("formulation") == "inkling-joint2-r16-memory128-v1":
            from .wide_joint2 import load_wide_packet

            return load_wide_packet(packet, tower)
        if isinstance(formulation, dict) and formulation.get("formulation") == "particle-joint2-r16-v1":
            from .joint2_slider import load_joint2_packet

            return load_joint2_packet(packet, tower)
        if run["targets"] == attention_targets(tower):
            layers = None
        elif run["targets"] == attention_targets(tower, BAND):
            layers = BAND
        else:
            raise ValueError("unexpected Inkling q/o targets")
        slider = Slider(tower, layers)
        try:
            slider.load_state_dict(packet["slider"])
        except BaseException:
            slider.close()
            raise
        return slider.eval(), run
    if tower is not None:
        raise ValueError("pass band= for an exit-only checkpoint")
    slider = DeloopSlider.from_metadata(packet["metadata"])
    slider.load_state_dict(packet["slider"])
    slider.eval()
    if band is not None:
        slider.attach(band)
    return slider, packet.get("run", {})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Distil T=3 loop behaviour into T=1 + slider")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True, help="output directory for checkpoint + history")
    args = parser.parse_args(argv)

    cfg = DeloopConfig.from_json(args.config)
    model, band, slider, history = run_training(cfg)
    out = Path(args.out)
    checkpoint = save_checkpoint(
        slider, out / "deloop-slider.pt", run_metadata={"config": cfg.as_dict()}
    )
    (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"checkpoint: {checkpoint}")
    print(f"final: {json.dumps(history[-1])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
