"""Counterfactual memory substitutions on ARC validation. Never a one-bank qualification."""

from contextlib import contextmanager
from pathlib import Path

import torch
from audit_joint2_memory import branch
from compare_joint2_v20 import require
from extend_joint2 import END
from run_empf import guard, read
from run_joint2_content import ROOT, ROTATION
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import case, get_runtime, report
from search_checkpoint_alpha import encoded, score
from teacher_message_check import split_regions

from deloop_inkling.joint2_slider import MEMORY
from deloop_inkling.native_inkling import MASTER

DEST = ROOT / "crossover"
# Keep both possible recipient networks fixed in turn. For content spans the
# complement includes the header and trailer. Decision means the last colon.
TRIALS = [
    ("rotated", "content", "content"),
    ("rotated", "content", "decision"),
    ("content", "rotated", "decision"),
    ("content", "rotated", "template"),
]


def splice(recipient, donor, bounds, region):
    a, _, c = bounds
    require(
        recipient.shape == donor.shape
        and recipient.ndim == 3
        and 0 < a < c < recipient.size(1) - 1,
        "unaligned memory vectors",
    )
    if region == "decision":
        return torch.cat((recipient[:, :-1], donor[:, -1:]), 1)
    if region == "content":
        return torch.cat((recipient[:, :a], donor[:, a:c], recipient[:, c:]), 1)
    if region == "template":
        return splice(donor, recipient, bounds, "content")
    raise ValueError("wrong memory region")


@contextmanager
def intervention(slider, alternate, bounds, region):
    calls = []

    def swap(host, inputs, result):
        (hidden,) = inputs
        calls.append(1)
        if region == "identity":
            replacement = alternate(hidden)
            require(
                torch.equal(result, replacement),
                "standalone head differs from live branch",
            )
            return replacement
        return splice(result, alternate(hidden), bounds, region)

    with slider.projections[MEMORY].register_forward_hook(swap):
        yield
    require(len(calls) == 1, "expected one memory prediction per prompt")


def outcome(items):
    return {
        "items": items,
        "correct": sum(i["choice"] == i["gold"] for i in items),
        "total": len(items),
    }


@torch.no_grad()
def run():
    val = ROTATION / "transfer/validation.json"
    rows = read(val)
    require(
        len(rows) == 247
        and digest(val) == read(ROOT / "plan.json")["validation_sha256"],
        "wrong validation set",
    )
    DEST.mkdir(exist_ok=True)
    checkpoints = {tag: digest(case(tag)[1]) for tag in ("rotated", "content")}
    settings = {
        "status": "diagnostic only, two separately trained memory heads, one frozen backbone pass, no teacher input, no optimizer, no checkpoint or strength selection",
        "student_passes": 1,
        "step": END,
        "strength": 1.0,
        "base": MASTER,
        "validation": digest(val),
        "raw": checkpoints,
        "interventions": [list(t) for t in TRIALS],
        "source": digest(Path(__file__)),
    }
    frozen_json(DEST / "plan.json", settings)
    rt = get_runtime()
    inputs = encoded(rt, rows)
    bounds = [
        split_regions(
            rt.tokenizer,
            {"question": q["question"], "choices": q["choices"]},
            ids[0].tolist(),
        )
        for q, (_, _, ids, _) in zip(rows, inputs, strict=True)
    ]
    data = {}
    for key in ("fixed", "t1", "t3", "rotated", "content"):
        old = (
            ROOT / "arc" if key == "content" else ROTATION / "transfer"
        ) / f"{key}-validation.json"
        obj = read(old)
        require(
            obj["config"]["panel_sha256"] == settings["validation"]
            and (
                key not in checkpoints
                or obj["config"]["checkpoint_sha256"] == checkpoints[key]
            ),
            "control changed",
        )
        data[key] = obj["outcome"]
    probes = [0, 123, 246]
    heads = {k: branch(case(k)[1], rt.device)[0] for k in checkpoints}
    by_trial = {}
    for recipient, alternate, region in TRIALS:
        tag = f"{recipient}-with-{alternate}-{region}"
        path = DEST / f"{tag}.json"
        _, raw, _, _, _, _, load = case(recipient)
        slider, _ = load(raw, rt.model.model)
        try:
            for k in probes:
                with intervention(slider, heads[recipient], bounds[k], "identity"):
                    test = score(rt, slider, 1.0, [inputs[k]], 1)
                require(
                    test["items"][0] == data[recipient]["items"][k],
                    "unchanged logit vectors failed",
                )
            if not path.exists():
                items = []
                for k, example in enumerate(inputs):
                    if k % 8 == 0:
                        guard(rt.device)
                    with intervention(slider, heads[alternate], bounds[k], region):
                        prediction = score(rt, slider, 1.0, [example], 1)
                    items.extend(prediction["items"])
                frozen_json(path, outcome(items))
            data[tag] = read(path)
            guard(rt.device)
            original = score(rt, slider, 1.0, [inputs[0]], 1)
            require(
                original["items"][0] == data[recipient]["items"][0], "hook not restored"
            )
            by_trial[tag] = recipient
            print(tag, data[tag]["correct"], "/247", flush=True)
        finally:
            slider.close()
    results = report(rows, data)
    frozen_json(DEST / "scores.json", results)
    for label, control in by_trial.items():
        print(label, results[label]["paired"][control], flush=True)


if __name__ == "__main__":
    run()
