"""CPU contract tests for the deloop machinery (our code only, hermetic)."""
import pytest
import torch

from deloop_inkling.config import DeloopConfig
from deloop_inkling.harvest import harvest_pair
from deloop_inkling.looped import set_passes, wrap_decoder
from deloop_inkling.model import build_tiny_model, make_batches
from deloop_inkling.slider import DeloopSlider
from deloop_inkling.train import build_student, load_checkpoint, run_training, save_checkpoint


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids.unsqueeze(0), use_cache=False).logits


@pytest.fixture()
def tiny():
    return build_tiny_model(seed=7)


@pytest.fixture()
def batch():
    return make_batches(11, 1, 16, 128)[0]


def test_loop_t1_is_stock_bitexact(tiny, batch):
    reference = _logits(tiny, batch)
    wrap_decoder(tiny, 2, 6, passes=1)
    assert torch.equal(_logits(tiny, batch), reference)


def test_loop_depth_switchable_and_t3_differs(tiny, batch):
    reference = _logits(tiny, batch)
    wrap_decoder(tiny, 2, 6, passes=1)
    set_passes(tiny, 3)
    looped = _logits(tiny, batch)
    assert not torch.equal(looped, reference)
    assert torch.isfinite(looped).all()
    set_passes(tiny, 1)
    assert torch.equal(_logits(tiny, batch), reference)


def test_wrap_rejects_bad_band(tiny):
    with pytest.raises(ValueError):
        wrap_decoder(tiny, 6, 6)
    with pytest.raises(ValueError):
        wrap_decoder(tiny, 2, 99)


def test_slider_zero_start_and_bitexact_bypass(tiny, batch):
    wrap_decoder(tiny, 2, 6, passes=1)
    reference = _logits(tiny, batch)
    width = tiny.config.hidden_size
    from deloop_inkling.looped import find_band

    slider = DeloopSlider(width).attach(find_band(tiny))
    try:
        # Zero-initialised up-projection: a fresh slider adds exactly
        # nothing even at full strength (the house zero-start contract).
        with slider.scaled(1.0):
            assert torch.equal(_logits(tiny, batch), reference)
        # Give the projection something to say: strength 1 must move the
        # output, strength 0 must still bypass bit-exactly.
        with torch.no_grad():
            slider.projection.up.weight.fill_(0.5)
        with slider.scaled(1.0):
            assert not torch.equal(_logits(tiny, batch), reference)
        with slider.scaled(0.0):
            assert torch.equal(_logits(tiny, batch), reference)
        # Outside any context the multiplier restores to 1.
        assert slider.multiplier == 1.0
    finally:
        slider.close()


def test_slider_strength_validation(tiny):
    slider = DeloopSlider(tiny.config.hidden_size)
    for bad in (1.1, -0.1, float("nan")):
        with pytest.raises(ValueError):
            with slider.scaled(bad):
                pass


def test_harvest_shapes_and_delta_identity(tiny):
    band = wrap_decoder(tiny, 2, 6)
    batches = make_batches(3, 4, 12, 128)
    result = harvest_pair(tiny, band, batches, teacher_passes=3, student_passes=1)
    width = tiny.config.hidden_size
    assert result["h_student"].shape == (4, 12, width)
    assert result["h_teacher"].shape == (4, 12, width)
    assert torch.equal(result["delta"], result["h_teacher"] - result["h_student"])
    stats = result["stats"]
    assert stats["relative_delta"] > 0  # the loop does add something at toy scale
    assert stats["delta_norm_mean"] > 0


def test_training_moves_only_the_slider(tmp_path):
    cfg = DeloopConfig(steps=3, n_prompts=4, seq_len=12)
    model, band, slider, history = run_training(cfg)
    assert len(history) == 3
    assert all(
        torch.isfinite(torch.tensor([row["kl"], row["hidden_mse"]])).all()
        for row in history
    )
    # The up-projection started at exactly zero and must have trained away.
    assert torch.count_nonzero(slider.projection.up.weight) > 0
    # Every base parameter is frozen.
    assert all(not p.requires_grad for p in model.parameters())


def test_checkpoint_roundtrip(tmp_path):
    cfg = DeloopConfig(steps=2, n_prompts=4, seq_len=12)
    model, band, slider, _ = run_training(cfg)
    path = save_checkpoint(slider, tmp_path / "slider.pt", run_metadata={"toy": True})
    ids = make_batches(5, 1, 12, 128)[0]
    with slider.scaled(1.0):
        expected = _logits(model, ids)

    model2, band2, fresh = build_student(cfg)
    loaded, run = load_checkpoint(path)
    fresh.load_state_dict(loaded.state_dict())
    assert run == {"toy": True}
    with fresh.scaled(1.0):
        actual = _logits(model2, ids)
    # Same seed -> same base weights; the loaded slider must reproduce the
    # trained student's logits exactly.
    assert torch.equal(actual, expected)
