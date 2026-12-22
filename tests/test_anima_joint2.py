"""Joint2 contracts on random CPU fixtures, with no native model or stored data."""

import importlib
import sys
from functools import partial
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_attention_message_slider import MemoryTower
from torch import nn


@pytest.fixture
def binding(monkeypatch):
    pytest.importorskip("particle_sliders.joint2")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    if version("particlegan") != "0.19.0":
        pytest.skip("this cohort requires the 0.19.0 release")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(61)
        yield importlib.import_module("anima_joint2")


def test_shared_mixer_and_memory_use_one_bank_with_native_bypass(binding):
    tower = MemoryTower(136).requires_grad_(False)
    x = torch.randn(1, 5, 136)
    plain, teacher = tower(x), tower(x, native_messages=True)
    slider = binding.Joint2Slider(tower, torch.eye(136)[:, :128])
    try:
        branches = list(slider.projections.values())
        assert len(branches) == 25 and len(slider.names) == 25
        assert all(b.rank == 16 and b.scale == 0.5 for b in branches)
        assert all(
            b.net is slider.net and b._particles is slider.particles for b in branches
        )
        assert (
            sum(isinstance(m, binding.joint2.SharedMixingNet) for m in slider.modules())
            == 1
        )
        assert len({id(b.router) for b in branches}) == 25
        assert tuple(slider.particles.shape) == (256, 4)
        shapes = [(b.down.in_features, b.up.out_features) for b in branches]
        assert (
            sum(p.numel() for p in slider.parameters())
            == binding.joint2.parameter_count(shapes) + 12
        )
        for i, layer in enumerate(tower.layers):
            for role in ("q", "k", "v", "o"):
                host = getattr(layer.self_attn, role + "_proj").linear
                assert hasattr(host, "_inkling_slider") == (
                    6 <= i <= 17 and role in {"q", "o"}
                )
        with slider.scaled(1.0) as state:
            last = tower(x)
            assert torch.equal(last, plain) and torch.equal(state.prediction, x)
            ups = [b.up.weight for b in branches[:-1]]
            assert all(g.count_nonzero() for g in torch.autograd.grad(last.sum(), ups))
        with torch.no_grad():
            for branch in branches:
                branch.up.weight.normal_(std=1e-3)
            slider.message_gains.fill_(0.2)
        with slider.scaled(1.0):
            effect = tower(x)
            assert not torch.equal(effect, plain)
            repeat = importlib.import_module("arc_benchmark").repeat_bridges
            with repeat(slider, binding.BAND, 3) as calls:
                assert not torch.equal(tower(x), effect)
            assert len(calls) == 24 and set(calls.values()) == {3}
            assert "loop_exit_memory" not in calls
            with slider.scaled(0.0):
                assert torch.equal(tower(x), plain)
                assert torch.equal(tower(x, native_messages=True), teacher)
            assert torch.equal(tower(x), effect)
            effect.sum().backward()
            assert slider.particles.grad.count_nonzero()
            assert all(p.grad.count_nonzero() for p in slider.net.parameters())
            assert all(p.grad is None for p in tower.parameters())
        with pytest.raises(ValueError, match="distinct free"):
            binding.Joint2Slider(tower, torch.eye(136)[:, :128])
    finally:
        slider.close()
    assert torch.equal(tower(x), plain)


@pytest.mark.parametrize("form", ["joint2", "joint-memvis"])
def test_native_width_critic_matches_core_at_every_site(binding, form):
    joint = binding.joint2
    encoder = joint.critic(2304, channel_axis=-1, memory=form == joint.MEMORY_FORM)
    critic = binding.SiteCritic(encoder)
    response = torch.randn(2, 119808, requires_grad=True)
    target, neutral = torch.randn_like(response), torch.randn_like(response)
    cond = joint.pair_condition(target, neutral)
    assert torch.equal(cond, torch.cat([target, neutral], dim=1))
    score = critic(response, cond)
    candidate = target + response

    def j(a, b):
        sites = [v.reshape(2, 52, 2304) for v in (a, b, neutral)]
        return encoder.enc(torch.cat(sites, dim=-1)).flatten(1).mean(1)

    reference = j(candidate, target)
    if form == joint.PLAIN_FORM:
        reference = (reference - j(target, candidate)) / 2
        assert torch.equal(
            critic(torch.zeros_like(response), cond), torch.zeros_like(score)
        )
        swapped = critic(target - candidate, joint.pair_condition(candidate, neutral))
        torch.testing.assert_close(score, -swapped)
    assert torch.equal(score, reference)
    score.sum().backward()
    assert (response.grad.reshape(2, 52, 2304).abs().sum(-1) > 0).all()


class FakeRuntime:
    device = torch.device("cpu")

    def __init__(self, width):
        self.identity = {"fixture": "small frozen test tower"}
        self.model = nn.Module()
        self.model.model = MemoryTower(width).requires_grad_(False)
        for layer in self.model.model.layers:
            layer.is_block_boundary = False


def toy_components(binding, form, monkeypatch):
    from empf_band import BandPairs
    from particle_sliders.audio import AudioRow

    width = 136
    rt = FakeRuntime(width)
    tower = rt.model.model
    monkeypatch.setattr(binding, "WIDTH", width)
    monkeypatch.setattr(binding, "RESPONSE_WIDTH", 52 * width)
    monkeypatch.setattr(
        importlib.import_module("verify_anima_joint2"), "RESPONSE_WIDTH", 52 * width
    )
    monkeypatch.setattr(binding.memory, "MEMORY_SIZE", 4 * width)
    monkeypatch.setattr(binding.memory, "HIDDEN", 48 * width)
    records = []
    for index in range(2):
        ids = (index, 2, 3, 4, 5)
        x = torch.randn(1, len(ids), width)
        with binding.memory.capture(rt.model) as (states, _):
            tower(x)
        neutral = torch.stack([states[i][0] for i in binding.BAND], dim=1)
        records.append(
            {
                "row": AudioRow(ids, ids),
                "ids": ids,
                "labels": (),
                "offset": 1,
                "neutral": neutral,
                "target": torch.randn_like(neutral),
                "loop_memory": torch.randn_like(x[0]),
                "entry": (x, x.unsqueeze(-2), {i: {} for i in binding.BAND}),
            }
        )
    data = BandPairs(
        {r["ids"]: r["entry"] for r in records},
        binding.Joint2Corpus(records, "fixture", "fixture-memory", rt),
        None,
    )
    kwargs = {
        "schedule_steps": 6000,
        "directions": torch.eye(width)[:, :128],
        "form": form,
        "rates": {"lr": 0.0049932, "d_lr_mult": 2.2, "prior_lr_mult": 8.23},
    }
    return rt, data, kwargs


@pytest.mark.parametrize("form", ["joint2", "joint-memvis"])
def test_pg0190_no_update_and_raw_full_contract(binding, form, monkeypatch, tmp_path):
    from run_empf import raw, up_weight
    from verify_anima_joint2 import gradients
    from verify_value_resume import compare

    rt, data, kwargs = toy_components(binding, form, monkeypatch)
    tower = rt.model.model
    native, game = binding.create_game(rt, data, "anima-" + form, 18, "stock", **kwargs)
    try:
        from particle_sliders.joint2_game import Joint2Game

        assert type(game) is Joint2Game
        assert game.boundary_mode == "strict"
        assert game.recipe.optimizer_family == "unified_v21_equil"
        assert game.signature["pg_release_wheel_sha256"] == binding.PG_WHEEL_SHA
        assert game.signature["pg_sources_sha256"] == binding.PG_SOURCES_SHA
        assert game.signature["formulation"] == binding.joint2.geometry(form)
        assert (
            native.slider.message_gains
            is native.slider.projections["loop_exit_memory"].message_gains
        )
        assert game.recipe.name == "unified_v21" and game.loss.cond_ot_weight == 1.5
        assert game.signature["pg_source_profile"] == "release-0.19.0"
        assert (
            native.metadata()["pg_domain_gate"]["pg_source_profile"] == "release-0.19.0"
        )
        assert native.initialization["particlegan"]["version"] == "0.19.0"
        assert not game.recipe.ema_decay and not game.recipe.serve_average
        assert game.prior.z is native.slider.particles
        assert all(
            up_weight(branch) is branch.up.weight
            for branch in native.slider.projections.values()
        )
        state = game.state_dict()
        game.load_state_dict(state)
        assert compare(game.state_dict(), state) > 0
        with game._model_stream():
            diagnostics = gradients(game)
        assert diagnostics["nonzero_up_gradients"] == 25
        assert diagnostics["weighted_transport"] > 0
        assert game.completed_steps == 0
        compare(game.network.state_dict(), state["network"])
        compare(game.critic.state_dict(), state["critic"])
        raw(rt, tmp_path, 0, native, game, seed=18)
    finally:
        native.slider.close()
    path = tmp_path / "RAW-0.pt"
    from deloop_inkling.joint2_slider import RAW_RELEASES, load_joint2_checkpoint
    from deloop_inkling.train import load_checkpoint

    restored, meta = load_checkpoint(path, tower=tower)
    try:
        assert meta["formulation"] == binding.joint2.geometry(form)
        compare(restored.state_dict(), native.slider.state_dict())
    finally:
        restored.close()
    packet = torch.load(path, weights_only=True)
    # Both PG releases share inference geometry. A mixed release stamp must
    # fail before a single attention host has been modified.
    current = packet["run"].copy()
    packet["run"]["pg_version"] = "0.18.1"
    torch.save(packet, path)
    with pytest.raises(ValueError, match="incompatible"):
        load_checkpoint(path, tower=tower)
    packet["run"].update(RAW_RELEASES["0.18.1"])
    packet["run"]["formulation"] = binding.joint2.geometry(form, pg_version="0.18.1")
    torch.save(packet, path)
    restored, meta = load_checkpoint(path, tower=tower)
    try:
        assert meta["recipe"] == "unified_v20"
        compare(restored.state_dict(), native.slider.state_dict())
    finally:
        restored.close()
    packet["run"] = current
    for key in ("anima_source", "core_source", "hypergan_source", "inkling_source"):
        original = packet["run"].pop(key)
        torch.save(packet, path)
        with pytest.raises(ValueError, match="incompatible"):
            load_checkpoint(path, tower=tower)
        packet["run"][key] = original
    basis = packet["slider"]["projections.loop_exit_memory.directions"]
    basis[0, 0] = 0
    torch.save(packet, path)
    with pytest.raises(ValueError, match="incompatible"):
        load_checkpoint(path, tower=tower)
    basis[0, 0] = 1
    packet["run"]["response_binding"] = "inkling-deloop-whole-prefix-anima-cycle28"
    torch.save(packet, path)
    with pytest.raises(ValueError, match="incompatible"):
        load_joint2_checkpoint(path, tower)
    assert not hasattr(tower.layers[6].self_attn.q_proj.linear, "_inkling_slider")


def test_synthetic_optimizer_and_full_replay(binding, monkeypatch):
    from verify_value_resume import compare

    rt, data, kwargs = toy_components(binding, "joint2", monkeypatch)

    def construct():
        return binding.create_game(rt, data, "anima-joint2", 18, "stock", **kwargs)

    native, game = construct()
    try:
        before = native.particles.detach().clone()
        assert game.step()["step"] == 1
        assert all(
            p.up.weight.count_nonzero() for p in native.slider.projections.values()
        )
        assert not torch.equal(before, native.particles)
        first = game.state_dict()
        reference = game.step()
        expected = game.state_dict()
    finally:
        native.slider.close()
    restored, replay = construct()
    try:
        replay.load_state_dict(first)
        assert replay.step() == reference
        assert compare(replay.state_dict(), expected) > 0
    finally:
        restored.slider.close()


def test_synthetic_screen_writes_replayable_raw_and_diagnostic_frames(
    binding, monkeypatch, tmp_path
):
    """Run the actual logging / checkpoint path on random tensors only."""
    import run_empf as runner
    from continue_memory_screen import verified_raw

    from deloop_inkling.train import load_checkpoint

    rt, data, kwargs = toy_components(binding, "joint2", monkeypatch)
    rt.tensor = lambda ids: torch.tensor([ids])
    rt.model.config = SimpleNamespace()
    x = data.rows.records[0]["entry"][0]

    def forward(input_ids, use_cache=False):
        hidden = x
        for _ in range(rt.model.model.config.loop_num_passes):
            hidden = rt.model.model(hidden)
        return SimpleNamespace(logits=hidden)

    rt.model.forward = forward
    rt.tokenizer = lambda ids, **kwargs: SimpleNamespace(input_ids=rt.tensor(ids))
    prompts = tmp_path / "prompts.json"
    runner.write_json(prompts, {"heldout": [data.rows.records[0]["ids"]]})
    monkeypatch.setattr(runner, "PROMPTS", prompts)
    monkeypatch.setattr(runner, "OUT", tmp_path)
    monkeypatch.setattr(runner, "SCREEN", 2)
    monkeypatch.setattr(runner, "guard", lambda device: None)
    schedule = kwargs.pop("schedule_steps")
    arm = "anima-joint2"
    runner.train(
        rt,
        data,
        arm,
        2,
        18,
        per_update=True,
        schedule_steps=schedule,
        game_factory=partial(binding.create_game, **kwargs),
    )
    folder = tmp_path / arm
    for i in (1, 2):
        frame = runner.read(folder / "frames" / f"{i}.json")
        assert (
            frame["step"] == i and frame["g_loss"] == frame["optimizer_stats"]["g_loss"]
        )
        assert frame["metrics"]["mean_band_mse"] > 0
        assert frame["metrics"]["kl_to_teacher"] > 0
    assert runner.read(folder / "verification-2.json")["changed_branches"] == 25
    assert (folder / "FULL-2.pt").is_file()
    plain = rt.model.model(x)
    slider, meta = load_checkpoint(verified_raw(folder, 2), tower=rt.model.model)
    try:
        assert meta["steps"] == 2
        with slider.scaled(0.0):
            assert torch.equal(plain, rt.model.model(x))
        with slider.scaled(1.0):
            assert not torch.equal(plain, rt.model.model(x))
    finally:
        slider.close()


@pytest.mark.parametrize(
    "flags, expected",
    [
        ([], "run_anima_joint2.py"),
        (["--verify"], "run_anima_joint2.py"),
        (["--formulation", "paired"], "run_empf.py"),
        (["--formulation=legacy"], "run_empf.py"),
    ],
)
def test_runner_selection(monkeypatch, flags, expected):
    from deloop_inkling import empf_cli

    launches = []
    monkeypatch.setattr(sys, "argv", ["deloop-inkling", *flags])
    monkeypatch.setattr(empf_cli, "launch", launches.append)
    empf_cli.main()
    assert launches == [expected]


def test_default_cli_is_read_only(binding, monkeypatch, tmp_path, capsys):
    cli = importlib.import_module("run_anima_joint2")
    monkeypatch.setattr(cli, "protocol", lambda form: {"critic": form})
    monkeypatch.setattr(cli, "prepare", lambda *a, **kw: pytest.fail("model loaded"))
    monkeypatch.setattr(cli, "screen", lambda *a: pytest.fail("started training"))
    cli.main([])
    assert '"optimizer_updates": 0' in capsys.readouterr().out
    for flags in (["--train"], ["--verify", "--train"], ["--runs", str(tmp_path)]):
        with pytest.raises(SystemExit):
            cli.main(flags)
    assert not list(tmp_path.iterdir())
