"""Verbatim checkpoint samples. Observations never decide training or selection."""

import logging

import torch

from deloop_inkling.native_inkling import write_json

logger = logging.getLogger(__name__)
REPLY_INTERVAL = 200
PROMPTS = (
    "Name two vegetables.",
    "What does a thermometer measure?",
    "Give a short instruction for boiling an egg.",
)


def reply_due(step):
    return step > 0 and step % REPLY_INTERVAL == 0


def observe_replies(runtime, slider, directory, step):
    if not reply_due(step):
        return
    path = directory / f"replies-{step}.json"
    if path.exists():
        return
    if not all((directory / f"{kind}-{step}.pt").is_file() for kind in ("RAW", "FULL")):
        logger.warning(
            "Skipped step %s replies because its checkpoint is missing", step
        )
        return
    report = {"step": step, "max_new_tokens": 24, "rows": []}
    try:
        devices = [runtime.device] if runtime.device.type == "cuda" else []
        with torch.no_grad(), torch.random.fork_rng(devices=devices):
            for prompt in PROMPTS:
                with slider.scaled(0.0):
                    plain = runtime.render(prompt, 24)
                with slider.scaled(1.0):
                    enabled = runtime.render(prompt, 24)
                report["rows"].append(
                    {"prompt": prompt, "plain_t1": plain, "slider_t1": enabled}
                )
        report["status"] = "measured"
    except Exception as error:
        report.update(status="unmeasured", error=f"{type(error).__name__}: {error}")
        logger.exception("Step %s reply generation failed", step)
    try:
        write_json(path, report)
    except OSError:
        logger.exception("Could not persist step %s replies", step)
