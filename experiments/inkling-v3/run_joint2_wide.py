"""Matched wide-memory arm with the original Joint2 discriminator and PG game."""

import argparse
import fcntl
import os
from functools import partial
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import anima_joint2 as stock
import run_joint2_content as content
import torch
from compare_joint2_v20 import require
from extend_joint2 import ARM, END
from particle_sliders import joint2
from run_anima_joint2 import BUDGET, SEED, prepare, verify
from run_reasoning_screen import digest, frozen_json

from deloop_inkling import wide_joint2 as wide
from deloop_inkling.joint2_slider import MEMORY, basis_hash

ROOT = content.ROOT.with_name("inkling-joint2-v21-content4-wide-896")


class WideResponse(stock.Joint2Response):
    family = wide.FAMILY

    def metadata(self):
        return {
            **super().metadata(),
            "memory_rank": wide.BASIS_WIDTH,
            "memory_lanes": wide.LANES,
        }


def create_game(
    rt, data, arm, seed, critic_kind, *, schedule_steps, directions, rates, form
):
    """Keep all release checks, initialization laws, optimizer and loss intact."""
    stock.check_release()
    require(
        arm == f"anima-{form}"
        and form == joint2.PLAIN_FORM
        and critic_kind == "stock"
        and set(rates) == {"lr", "d_lr_mult", "prior_lr_mult"},
        "wrong arm, critic, or overrides",
    )
    with stock.seeded(seed, [rt.device.index] if rt.device.type == "cuda" else []):
        slider = wide.WideJoint2Slider(rt.model.model, directions)
        try:
            native = WideResponse(rt, data.entries, slider)
            encoder = joint2.critic(stock.WIDTH, channel_axis=-1, memory=False).to(
                rt.device
            )
            native.initialization = joint2.initialize_fresh(
                slider,
                encoder,
                particles=slider.particles,
                seed=seed,
                cohort_id=arm,
                source_identity={
                    "model": stock.MASTER,
                    "anima": stock.ANIMA_SOURCE,
                    "core": stock.CORE_SOURCE,
                    "particlegan": stock.PG_VERSION,
                    "binding": digest(Path(__file__)),
                    "basis_sha256": basis_hash(directions),
                    "decoder": digest(Path(wide.__file__)),
                },
            )
            game = stock.Joint2Game(
                native,
                data.rows,
                stock.SiteCritic(encoder),
                particles=slider.particles,
                preset=joint2.PRESET,
                sigma=joint2.SIGMA,
                response_scale=joint2.RESPONSE_SCALE,
                pg_source_profile=stock.PG_PROFILE,
                optimizer_dense_profile="recipe",
                response_domain="continuous_vector",
                penalty_input_domain="continuous",
                total_steps=schedule_steps,
                seed=seed,
                batch_size=2,
                recipe_overrides=rates,
                ema_decay=None,
                boundary_mode="strict",
            )
            stock.validate_game(game, form)
            require(
                all(
                    branch.rank == (128 if key == MEMORY else 16)
                    for key, branch in slider.projections.items()
                )
                and native.family == wide.FAMILY,
                "incorrect binding or ranks",
            )
            game._signature.update(
                formulation=wide.geometry(),
                inkling_source=stock.INKLING_SOURCE,
                hypergan_source=stock.HYPERGAN_SOURCE,
                anima_source=stock.ANIMA_SOURCE,
                core_source=stock.CORE_SOURCE,
                inkling_binding=wide.FAMILY,
                basis_sha256=basis_hash(directions),
            )
            return native, game
        except BaseException:
            slider.close()
            raise


def make_factory(base):
    require(
        base.func is stock.create_game and not base.args, "unexpected paired factory"
    )
    return partial(create_game, **base.keywords)


def protocol():
    common = content.protocol()
    require(
        common == content.runner.read(content.ROOT / "plan.json"), "changed content arm"
    )
    return {
        **common,
        "source": {
            **common["source"],
            "run_joint2_wide.py": digest(Path(__file__)),
            "wide_joint2.py": digest(Path(wide.__file__)),
            "train.py": digest(Path(wide.__file__).with_name("train.py")),
        },
        "formulation": wide.geometry(),
        "response_binding": wide.FAMILY,
        "change": "Memory down/up rank 16 to 128. Eight 16-D groups use the same router, mixer and particles. Memory alpha/rank 8/128. Q/O unchanged.",
        "primary": "Latest step 896 ARC accuracy vs content4 rank 16 at strength 1, one pass on 192 and 247. Additional untouched confirmation after both models freeze.",
        "additional_trainables": (2304 + 129) * (128 - 16),
        "position_table": content.runner.read(content.ROOT / "positions.json")[
            "sha256"
        ],
    }


def qualify(settings, table):
    rt, data, _, base = prepare(settings, checking=True, storage="resident")
    data = content.dataset(rt, data, table)
    factory = make_factory(base)
    # Compare every unaffected parameter at initialization, including the
    # shared particle bank and the entire critic, before differentiating.
    original, reference = base(rt, data, ARM, SEED, "stock", schedule_steps=BUDGET)
    try:
        init = {k: v.detach().clone() for k, v in original.slider.state_dict().items()}
        critic = content.runner.render_hash(reference.critic.state_dict())
        count = sum(p.numel() for p in original.slider.parameters())
    finally:
        original.slider.close()
    del reference, original
    new, game = factory(rt, data, ARM, SEED, "stock", schedule_steps=BUDGET)
    try:
        current = new.slider.state_dict()
        changed = sorted(k for k, t in init.items() if not torch.equal(t, current[k]))
        params = sum(p.numel() for p in new.slider.parameters())
        require(
            set(init) == set(current)
            and changed
            == [f"projections.{MEMORY}.{name}.weight" for name in ("down", "up")]
            and params - count == settings["additional_trainables"]
            and critic == content.runner.render_hash(game.critic.state_dict()),
            "uncontrolled initialization change",
        )
    finally:
        new.slider.close()
    del init, game, new, current
    proof = verify(rt, data, factory, ARM, SEED, BUDGET)
    frozen_json(
        ROOT / "proof/qualification.json",
        {
            "table_sha256": table["sha256"],
            "verification": proof,
            "changed_initial_tensors": changed,
            "critic": critic,
            "stock_trainables": count,
            "wide_trainables": params,
        },
    )
    print(
        "Verified wide memory initialization and gradients", params, proof, flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "qualify", "train"))
    args = parser.parse_args()
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = protocol()
        require(settings["updates"] == END, "wrong update count")
        table = content.stage(ROOT, settings, "Inkling · v21 · content · wide memory")
        require(
            table["sha256"] == settings["position_table"], "content locations changed"
        )
        if args.action == "qualify":
            qualify(settings, table)
        if args.action == "train":
            content.train(
                ROOT,
                settings,
                table,
                make_factory=make_factory,
                loader=wide.load_wide_checkpoint,
            )


if __name__ == "__main__":
    main()
