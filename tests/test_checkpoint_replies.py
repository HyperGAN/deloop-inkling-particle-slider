import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from deloop_inkling.empf.checkpoint_replies import observe_replies


@pytest.mark.parametrize("raises", [False, True])
def test_replies_observe_saved_200_step_checkpoints_only(tmp_path, raises):
    calls = []

    def render(prompt, limit):
        calls.append((prompt, limit))
        torch.rand(1)
        if raises:
            raise RuntimeError("sample generation unavailable")
        return {"text": "same same same same"}

    runtime = SimpleNamespace(device=torch.device("cpu"), render=render)
    slider = SimpleNamespace(scaled=lambda scale: nullcontext())
    rng = torch.get_rng_state()
    for n in (0, 28, 112, 199, 200, 201, 400):
        if n != 400:
            for kind in ("RAW", "FULL"):
                (tmp_path / f"{kind}-{n}.pt").touch()
        observe_replies(runtime, slider, tmp_path, n)
        observe_replies(runtime, slider, tmp_path, n)
    assert (tmp_path / "replies-200.json").exists()
    report = json.loads((tmp_path / "replies-200.json").read_text())
    assert report["status"] == ("unmeasured" if raises else "measured")
    assert len(calls) == (1 if raises else 6)
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert torch.equal(torch.get_rng_state(), rng)
    for kind in ("RAW", "FULL"):
        (tmp_path / f"{kind}-400.pt").touch()
    observe_replies(runtime, slider, tmp_path, 400)
    assert (tmp_path / "replies-400.json").exists()
