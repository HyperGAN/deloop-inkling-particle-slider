"""Resume the exact game using PyTorch checkpointing of frozen operations.

This is an execution variant only. The same modules, parameters, state and PG
implementation must pass strict restoration. Recompute frozen submodule internals
during backward on CUDA. The slider, its hooks and the attention projections
stay outside the recomputed functions. Their gradients must match exactly.
"""

import gc
from contextlib import ExitStack
from functools import wraps
from pathlib import Path

import torch
from torch.utils import checkpoint as checkpoint_activation

import audit_controller as audit
import controller_job as job
import controller_trial as trial
import train_controller as train
from compare_joint2_v20 import require
from controller_trial import ARM, END, ROOT, SCREEN
from run_empf import guard, read, render_hash
from run_reasoning_screen import digest, frozen_json
from verify_value_resume import compare


def checkpointed(forward):
    # Core runs a connectivity check with retain_graph=True, followed by the
    # generator backward. Use a reusable (default) recomputation context.
    @wraps(forward)
    def call(*args, **kwargs):
        if not torch.is_grad_enabled():
            return forward(*args, **kwargs)
        return checkpoint_activation.checkpoint(
            forward, *args, use_reentrant=False, preserve_rng_state=True, **kwargs
        )

    return call


def recompute(tower, scope, *, include_messages=False):
    """Recompute pure forwards. Leave every module call and hook in place."""
    targets = [tower.layers[i].mlp for i in range(6, 18)]
    if include_messages:
        targets.append(tower.message_input)
        for block in tower.layers[6:18]:
            targets.extend((block.attention_input, block.mlp_input))
            targets.extend(
                getattr(block, role + "_message_gate")
                for role in ("q", "k", "v", "mlp")
            )
    require(
        len({id(m) for m in targets}) == (85 if include_messages else 12)
        and all(
            not m.training and not any(p.requires_grad for p in m.parameters())
            for m in targets
        ),
        "requires distinct frozen native submodules",
    )
    for m in targets:
        if "forward" in vars(m):
            scope.callback(setattr, m, "forward", vars(m)["forward"])
        else:
            scope.callback(delattr, m, "forward")
        m.forward = checkpointed(m.forward)


def probe(game, sample):
    """Use the same fixed cotangent twice. No training loss or update is evaluated here."""
    slider = game.backend.slider
    params = dict(slider.named_parameters())
    output = game.backend.generated(sample)
    values = torch.autograd.grad(
        output, tuple(params.values()), grad_outputs=sample.target
    )
    grads = dict(zip(params, values, strict=True))
    require(
        all(torch.isfinite(g).all() for g in grads.values())
        and grads["particles"].count_nonzero()
        and all(p.grad is None for p in params.values()),
        "missing or nonfinite derivative",
    )
    return {
        "output": render_hash({"response": output}),
        "gradient": render_hash(grads),
        "checked_tensors": len(grads),
    }


def verify_execution(bundle, name, scope):
    rt, ds, make, dispatch, *_ = bundle
    folder = ROOT / name / ARM
    full = folder / f"FULL-{SCREEN}.pt"
    packet = train.commit.load(full)
    packet.pop("inkling_frame")
    index = min(
        range(len(ds.rows.records)), key=lambda i: len(ds.rows.records[i]["ids"])
    )
    sample = ds.rows.sample(index, 0)
    guard(rt.device)
    with dispatch(rt.model.model):
        native, game = make[name](
            rt, ds, ARM, train.SEED, "stock", schedule_steps=train.BUDGET
        )
        try:
            require(
                train.commit.ordinary(game.signature)
                == read(folder / "signature.json"),
                "changed game",
            )
            game.load_state_dict(packet)
            count = compare(game.state_dict(), packet)
            cpu = torch.random.get_rng_state()
            gpu = torch.cuda.get_rng_state(rt.device)
            reference = probe(game, sample)
            recompute(rt.model.model, scope, include_messages=True)
            repeated = probe(game, sample)
            require(
                reference == repeated
                and torch.equal(cpu, torch.random.get_rng_state())
                and torch.equal(gpu, torch.cuda.get_rng_state(rt.device))
                and game.completed_steps == SCREEN
                and compare(game.state_dict(), packet) == count
                and all(
                    p.grad is None and not p.requires_grad
                    for p in rt.model.parameters()
                ),
                "checkpointed backward, RNG or restored state differs",
            )
        finally:
            native.slider.close()
    frozen_json(
        ROOT / name / "proof/activation-replay-messages.json",
        {
            "source": digest(Path(__file__)),
            "pytorch": str(torch.__version__),
            "checkpoint_implementation": digest(Path(checkpoint_activation.__file__)),
            "selection": digest(ROOT / "decision.json"),
            "training": digest(ROOT / "training.json"),
            "full_112": digest(full),
            "state_tensors": count,
            "prompt": ds.rows.records[index]["question_id"],
            "direct": reference,
            "recomputed": repeated,
            "optimizer_updates": 0,
            "modules": "12 frozen MLPs, 24 residual inputs, 48 gates and message_input",
            "replay_includes_slider_hooks": False,
            "preserve_rng_state": True,
        },
    )
    print(
        "Exact step 112 state and CUDA response derivatives",
        count,
        reference,
        flush=True,
    )


def run():
    choice = audit.decision()
    name = choice["winner"]
    target = ROOT / name
    folder = target / ARM
    require(
        choice["promote"]
        and choice["raw"][name] == digest(trial.raw(name))
        and read(folder / f"verification-{SCREEN}.json")["full"]
        == digest(folder / f"FULL-{SCREEN}.pt")
        and not (folder / f"verification-{END}.json").exists(),
        "invalid continuation",
    )
    train.lock_source()
    train.bind(name)
    bundle = job.setup()
    rt, _, _, dispatch, *_ = bundle
    with ExitStack() as scope:
        verify_execution(bundle, name, scope)
        gc.collect()
        torch.cuda.empty_cache()
        # Also repeat the original real PG graph checks. The previously frozen
        # qualification includes both gradient hashes and both losses.
        job.qualify(name, bundle)
        gc.collect()
        torch.cuda.empty_cache()
        with dispatch(rt.model.model), train.graph(target, name, END):
            train.run_steps(name, bundle, END)


if __name__ == "__main__":
    with trial.lease():
        run()
