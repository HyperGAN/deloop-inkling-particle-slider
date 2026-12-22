"""Matched PG inputs and a zero-update qualification on the actual frozen Inkling."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from deloop_inkling import controller_joint2 as model
from deloop_inkling.native_inkling import MASTER
from deloop_inkling.train import load_checkpoint

import check_controller
import compact_joint2_training as compact
import controller_game
import controller_trial as trial
import joint2_split_scoring as scoring
import run_empf as runner
import run_joint2_history as paired
import train_joint2_scale as commit
from compare_joint2_v20 import require
from controller_trial import ARM, HISTORY, OLD, ROOT
from run_anima_joint2 import BUDGET, SEED
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from verify_joint2_history import verify_teacher
from verify_value_resume import compare


def setup():
    spec = trial.register()
    receipt = read(HISTORY / "proof/qualification.json")
    proof = receipt["verification"]
    table = read(OLD / "positions.json")
    require(
        spec["variants"] == model.VARIANTS
        and BUDGET == spec["schedule_steps"]
        and SEED == spec["seed"]
        and receipt["plan"] == digest(HISTORY / "plan.json")
        and receipt["table_sha256"] == table["sha256"]
        and proof["optimizer_updates"] == 0
        and proof["grouped_pg_gradients_exact"]
        and proof["fresh_identity"]
        and proof["zero_bypass"]
        and not proof["direct_logits_pending"]
        and (HISTORY / "diagnostic-prefix/manifest.json").is_file()
        and (ROOT / "proof/master.sha256").read_text().split()[0] == MASTER,
        "unverified previous release, training cache or schedule",
    )
    rt, control, _, base = compact.matched(read(OLD / "plan.json"), table)
    guard(rt.device)
    ds = paired.paired(rt, control, table)
    dispatch, verification = scoring.execution()
    require(verification["method"] == "ordered-16", "wrong dispatch")
    rt.identity["expert_activation"] = verification
    # Dense and sparse examples. Add the sparse observation only to the in-memory prefix.
    rows = [ds.rows.records[i] for i in (0, 448)]
    cache = rt.model.model.layers[0].cache.entries
    for row in rows:
        ids = tuple(row["ids"])
        entry = row["entry"][0]
        require(torch.equal(cache.setdefault(ids, entry), entry), "prefix changed")
    verify_teacher(rt, rows)
    ref, old = base(rt, control, ARM, SEED, "stock", schedule_steps=BUDGET)
    try:
        common = ref.slider.state_dict()
        ref_count = sum(p.numel() for p in ref.slider.parameters())
        critic = runner.render_hash(old.critic.state_dict())
        require(
            {"slider": runner.render_hash(common), "critic": critic}
            == read(OLD / ARM / "initial.json")
            and critic == read(HISTORY / ARM / "initial.json")["critic"],
            "original critic or initial parameters changed",
        )
    finally:
        ref.slider.close()
    print(
        "Verified both frozen native memories, teacher exits, answer logits and control initialization",
        flush=True,
    )
    basis = torch.load(paired.BASIS, map_location="cpu", weights_only=True)["basis"]
    factories = {k: controller_game.make_factory(base, basis, k) for k in trial.MODELS}
    return rt, ds, factories, dispatch, common, ref_count, critic


@torch.no_grad()
def causality(slider, inputs):
    memory = slider.projections[model.MEMORY]
    x = inputs.float()
    pivot = x.shape[1] // 2
    late, early = x.clone(), x.clone()
    early[:, :pivot].neg_()
    late[:, pivot:].neg_()
    with slider.scaled(1.0):
        original = memory(x)
        suffix = memory(late)
        prefix = memory(early)
        for a, b, c in zip(original, suffix, prefix, strict=True):
            require(
                torch.equal(a[:, :pivot], b[:, :pivot]),
                "future input changed earlier prediction",
            )
            require(
                (not torch.equal(a[:, pivot:], c[:, pivot:])) == bool(memory.context),
                "wrong context path",
            )
    return len(original)


def qualify(name, bundle):
    rt, ds, factories, dispatch, common, ref_count, critic = bundle
    guard(rt.device)
    x = ds.rows.records[0]
    ids = rt.tensor(x["ids"])
    make = factories[name]
    plain = commit.logits(rt, ids)
    native, game = make(rt, ds, ARM, SEED, "stock", schedule_steps=BUDGET)
    slider = native.slider
    try:
        state = slider.state_dict()
        count = sum(p.numel() for p in slider.parameters())
        initial = {
            "slider": runner.render_hash(state),
            "critic": runner.render_hash(game.critic.state_dict()),
        }
        require(
            initial["critic"] == critic
            and count > ref_count
            and all(torch.equal(state[k], v) for k, v in common.items())
            and all(not b.up.weight.count_nonzero() for b in branches(slider))
            and game.signature["objective"] == "g_adv+public_prior;d_adv+public_penalty"
            and game.loss.loss == "non_saturating"
            and game.loss.cond_ot_weight == 1.5
            and game.signature["pg_patch_sha256"] is None
            and game.recipe.optimizer_family == "unified_v21_equil",
            "unexpected initialization or learning objective",
        )
        for alpha in (0.0, 1.0):
            with slider.scaled(alpha):
                require(
                    torch.equal(plain, commit.logits(rt, ids)), "fresh identity failed"
                )
        # A zero up would hide leaks. Check the live contexts directly before training.
        features = x["entry"][0].to(rt.device, torch.float32)
        j = features.shape[1] // 2
        for context in slider.projections[model.MEMORY].context.values():
            with torch.no_grad():
                changed = features.clone()
                changed[:, j:].neg_()
                y = context(features)
                require(
                    torch.equal(y[:, :j], context(changed)[:, :j]),
                    "noncausal controller",
                )
                changed = features.clone()
                changed[:, :j].neg_()
                require(
                    not torch.equal(y[:, j:], context(changed)[:, j:]),
                    "no prefix attention",
                )
        packet = game.state_dict()
        game.load_state_dict(packet)
        restored = compare(game.state_dict(), packet)
        with game._model_stream():
            report = check_controller.gradients(game)
        compare(game.network.state_dict(), packet["network"])
        compare(game.critic.state_dict(), packet["critic"])
        require(
            game.completed_steps == 0
            and all(
                not p.requires_grad and p.grad is None for p in rt.model.parameters()
            ),
            "changed weights or base gradient",
        )
        with TemporaryDirectory(dir=ROOT) as temp:
            runner.raw(rt, Path(temp), 0, native, game, SEED)
            slider.close()
            back, _ = load_checkpoint(Path(temp) / "RAW-0.pt", tower=rt.model.model)
            try:
                reloaded = compare(back.state_dict(), state)
                with back.scaled(1.0):
                    require(
                        torch.equal(plain, commit.logits(rt, ids)), "RAW changed T1"
                    )
            finally:
                back.close()
        with dispatch(rt.model.model):
            check, other = make(rt, ds, ARM, SEED, "stock", schedule_steps=BUDGET)
            try:
                compare(check.slider.state_dict(), state)
                with check.slider.scaled(1.0):
                    require(
                        torch.equal(plain, commit.logits(rt, ids)),
                        "ordered execution changed T1",
                    )
                with other._model_stream():
                    require(
                        report == check_controller.gradients(other),
                        "ordered gradients changed",
                    )
                require(other.completed_steps == 0, "validation took a step")
            finally:
                check.slider.close()
        guard(rt.device)
        result = {
            **report,
            "name": name,
            "optimizer_updates": 0,
            "base_frozen": True,
            "fresh_identity": True,
            "zero_bypass": True,
            "logits_shape": list(plain.shape),
            "ordered_gradients_exact": True,
            "teacher_probes": [ds.rows.records[i]["question_id"] for i in (0, 448)],
            "initial": initial,
            "matched_original_tensors": len(common),
            "original_parameters": ref_count,
            "generator_parameters": count,
            "added_parameters": count - ref_count,
            "critic_parameters": sum(p.numel() for p in game.critic.parameters()),
            "raw_tensors": reloaded,
            "full_tensors": restored,
            "protocol": digest(ROOT / "protocol.json"),
        }
        frozen_json(ROOT / name / "proof/qualification.json", result)
        print(
            "Qualified",
            name,
            count,
            "parameters,",
            report["nonzero_up_gradients"],
            "nonzero up gradients",
            flush=True,
        )
    finally:
        slider.close()


def branches(slider):
    return [*slider.projections.values(), slider.projections[model.MEMORY].history]
