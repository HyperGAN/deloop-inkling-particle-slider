"""Synthetic checks of the original activation layout and residual boundaries."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def split(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    return importlib.import_module("split_joint2_forward")


def test_strided_checkpoint_retains_offset_and_stride(split):
    values = (
        torch.arange(4 * 3 * 2304, dtype=torch.float32)
        .to(torch.bfloat16)
        .reshape(1, 4, 3, 2304)
    )
    x = values[:, :, 2]
    packet = split.to_host(x)
    y = split.to_device(packet, "cpu")
    assert (
        torch.equal(y, x)
        and y.stride() == x.stride()
        and y.storage_offset() == x.storage_offset()
    )
    x.zero_()
    assert torch.count_nonzero(y)
    with pytest.raises(ValueError):
        split.to_device(dict(packet, offset=1 << 30), "cpu")
    with pytest.raises(ValueError):
        split.to_host(x.float())


def test_replay_slots_are_exact_and_uncached(split):
    tensors = {k: torch.rand(1, 4, 2304) for k in (5, 11, 17)}
    cache = SimpleNamespace(active=tensors)
    state = tensors[5]
    for i in range(6, 18):
        layer = SimpleNamespace(is_block_boundary=i in (6, 12), attention_type="full")
        slot = split.ReplaySlot(layer, i, cache)
        before = state
        state = slot(before, None, cache=None)
        assert state is tensors.get(i, before)
        with pytest.raises(ValueError):
            slot(state, None, cache=True)
    cache.active = None
    with pytest.raises(ValueError):
        slot(state, None, cache=None)


def test_staged_strength_schedule_and_record_order(split, monkeypatch):
    pytest.importorskip("particle_sliders.joint2")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    import split_joint2_readout as monitor

    from deloop_inkling.native_inkling import STRENGTHS

    assert monitor.measure_at(0) == (0.0,)
    for tick in range(1, 113):
        assert monitor.measure_at(tick) == (STRENGTHS if tick == 112 else (1.0,))
        assert monitor.serial_step(tick) == (tick in (28, 56, 84, 112))

    ids = [torch.tensor([[5, 9]]), torch.tensor([[1]])]
    targets = [torch.tensor([[5.0, -1.0], [0.0, 1.0]]), torch.tensor([[-1.0, 3.0]])]
    model_inputs = [targets[1], targets[0]]

    def outputs(_, inputs, saved):
        assert [i.shape[1] for i in inputs] == [1, 2]
        yield from saved

    monkeypatch.setattr(monitor, "project", outputs)
    packet = {
        "step": 1,
        "band_seconds": 1.0,
        "sweeps": [
            {
                "strength": 1.0,
                "panels": [[1, 0]],
                "pairs": [model_inputs],
                "metrics": torch.tensor([[0.25, *range(12)], [0.75, *range(1, 13)]]),
            }
        ],
    }
    row = monitor.replay_metrics(None, ids, targets, packet)[0]
    assert abs(row["kl_to_teacher"]) < 1e-6
    assert row["argmax_agreement"] == 1
    assert row["band_exit_cosine"] == 0.5
    assert row["band_exit_mse"] == 11.5
    assert row["mean_band_mse"] == 6
    assert row["layer_exit_mse"]["6"] == 0.5
    assert row["diagnostic_seconds"] >= 1
    packet["sweeps"][0]["panels"] = [[1, 1]]
    monkeypatch.setattr(monitor, "project", lambda *args: iter(model_inputs))
    with pytest.raises(ValueError, match="repeated prompt"):
        monitor.replay_metrics(None, ids, targets, packet)


def test_restore_cached_prelude_for_memory_projection(split):
    pytest.importorskip("particle_sliders.joint2")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    import native_joint2_layout as layout
    from split_joint2_readout import batch

    n = 13
    x = torch.arange(n * 2304).reshape(1, 2304, n).to(torch.bfloat16).transpose(1, 2)
    dense = x.contiguous()
    restored = layout.restore(dense)
    assert x.stride() != dense.stride()
    assert torch.equal(restored, x) and restored.stride() == x.stride()
    ids = torch.arange(n).unsqueeze(0)
    key = tuple(range(n))
    _, single = batch(SimpleNamespace(entries={key: restored}), [ids])
    assert torch.equal(single, x) and single.stride() == x.stride()
    with pytest.raises(ValueError):
        batch(SimpleNamespace(entries={key: dense}), [ids])
    with pytest.raises(ValueError):
        layout.restore(dense[:, :, :-1])
