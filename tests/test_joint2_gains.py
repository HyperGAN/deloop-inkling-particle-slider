"""Study design controls independent of any actual model outcomes."""

from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("inkling2_sliders.packed")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    return import_module("joint2_gain_study")


def test_predeclared_grid_is_unique_and_reserves_one_qualified_result(study):
    grid = study.trials()
    assert len(grid) == len(set(grid)) == len(set(map(study.code, grid))) == 26
    scores = {study.code(x): 100 for x in grid}
    original = study.code(study.CENTER)
    assert study.choose(scores) == {"scalar": original, "active": original}
    scores[study.code((0.0, 1.0, 1.0))] = 247
    assert study.choose(scores)["active"] == original
    combo = study.code((0.25, 0.5, 0.5))
    scores[combo] = 115
    assert study.choose(scores) == {"scalar": original, "active": combo}
    c = study.code((0.25,) * 3)
    scores[c] = 115
    assert study.choose(scores) == {"scalar": c, "active": c}
    del scores[combo]
    with pytest.raises(ValueError):
        study.choose(scores)


def test_independent_scales_restore_all_branches_after_success_or_error(study):
    class Slider:
        def __init__(self):
            self.projections = {
                str(k): SimpleNamespace(multiplier=0.0) for k in range(24)
            }
            self.projections[study.MEMORY] = SimpleNamespace(multiplier=0.0)

        @contextmanager
        def scaled(self, alpha):
            try:
                for p in self.projections.values():
                    p.multiplier = alpha
                yield SimpleNamespace(strength=alpha)
            finally:
                for p in self.projections.values():
                    p.multiplier = 0.0

    slider = Slider()
    for a, p, g in study.trials():
        wrapper = study.Controls(slider, (a, p, g))
        with wrapper.scaled(1) as state:
            assert state.strength == g
            assert slider.projections[study.MEMORY].multiplier == p
            assert all(slider.projections[str(i)].multiplier == a for i in range(24))
        assert all(b.multiplier == 0 for b in slider.projections.values())
    with pytest.raises(RuntimeError), wrapper.scaled(1):
        raise RuntimeError("aborted scoring")
    assert all(b.multiplier == 0 for b in slider.projections.values())
    with pytest.raises(ValueError), study.Controls(slider, (1.1, 0.5, 0.5)).scaled(1):
        pytest.fail("invalid gain was accepted")
