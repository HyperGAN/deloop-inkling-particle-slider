"""Check full-model invariants, then release the frozen prefix before a gradient check."""

import argparse
import fcntl
from pathlib import Path

import run_joint2_mixed as mixed
import torch
from activation_prefix import prepare_prefix
from compare_joint2_v20 import require
from extend_joint2 import ARM
from run_anima_joint2 import BUDGET, SEED, prepare, verify
from run_empf import guard
from run_reasoning_screen import digest, frozen_json
from verify_anima_joint2 import verify_teacher

from deloop_inkling.native_inkling import BAND, set_passes


def qualify(spec):
    root = spec.ROOT
    plan, table = spec.stage()
    rt, base, _, factory = prepare(plan, checking=True, storage="resident")
    data = spec.provider(rt, base, table)
    sample = data.rows.records[0]
    verify_teacher(rt, sample)
    set_passes(rt.model, 1)
    ids = rt.tensor(sample["ids"])

    @torch.no_grad()
    def logits():
        return rt.model(input_ids=ids, use_cache=False, logits_to_keep=0).logits

    plain = logits()
    original, game = factory(rt, data, ARM, SEED, "stock", schedule_steps=BUDGET)
    try:
        for strength in (0.0, 1.0):
            with original.slider.scaled(strength):
                require(torch.equal(plain, logits()), "full T1 identity failed")
        require(game.completed_steps == 0, "unexpected optimizer update")
    finally:
        original.slider.close()
    del original, game
    prefix = prepare_prefix(rt, data.rows.records, [])
    prefix.enter()
    prefix.keep_training_prefix_only()
    rt.frozen_prefix_layers = tuple(range(BAND.start))
    guard(rt.device)
    require(torch.equal(plain, logits()), "cached prefix changed T1")
    del plain
    proof = verify(rt, data, factory, ARM, SEED, BUDGET)
    proof.update(
        resident_expert_layers=list(range(BAND.start, 24)),
        full_native_fresh_identity=True,
        full_teacher_cache_exact=True,
        cached_prefix_logits_exact=True,
        gradient_prefix=list(rt.frozen_prefix_layers),
    )
    frozen_json(
        root / "proof/qualification.json",
        {
            "table_sha256": table["sha256"],
            "verification": proof,
            "verifier": digest(Path(__file__)),
        },
    )
    print(
        "Verified full identity and matching cached-prefix gradients", proof, flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("qualify",))
    args = parser.parse_args()
    with (mixed.ROOT.parent / f".{mixed.ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        qualify(mixed)
