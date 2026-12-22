import json

import pytest

from deloop_inkling.latent_selection import COMPARISON, select_rate


def write_candidate(root, name, layers, kl, old_correct, strength=1.0):
    folder = root / name
    folder.mkdir()
    (folder / f"verification-{COMPARISON}.json").write_text(
        json.dumps(
            dict(
                exact_zero=True,
                base_frozen=True,
                bank_changed=True,
                critic_changed=True,
            )
        )
    )
    (folder / f"fidelity-{COMPARISON}.json").write_text(
        json.dumps(
            dict(
                prompts=16,
                step=COMPARISON,
                prompt_sha256="same-split",
                metrics=dict(
                    strength=strength,
                    layer_exit_mse=dict(zip(range(6, 18), layers)),
                    mean_band_mse=sum(layers) / 12,
                    kl_to_teacher=kl,
                ),
            )
        )
    )
    (folder / f"dev48-{COMPARISON}.json").write_text(
        json.dumps({"correct": old_correct, "total": 48})
    )


def test_mean_latent_mse_is_the_only_rate_selector(tmp_path):
    write_candidate(tmp_path, "stock", [4.0] * 11 + [0.0], 0.01, 48)
    write_candidate(tmp_path, "generator-half", [1.0] * 11 + [7.0], 10.0, 0)
    result = select_rate(tmp_path, ("stock", "generator-half"))
    assert result["winner"] == "generator-half"
    assert result["rows"][1]["mean_band_mse"] == 1.5


def test_rejects_mismatched_strength(tmp_path):
    write_candidate(tmp_path, "stock", [1.0] * 12, 1.0, 20, strength=0.5)
    with pytest.raises(ValueError, match="incomparable"):
        select_rate(tmp_path, ("stock",))


def test_archived_reply_check_cannot_veto_measured_mse(tmp_path):
    for name, mse in (("stock", 3.0), ("generator-half", 2.0)):
        write_candidate(tmp_path, name, [mse] * 12, 1.0, 20)
    folder = tmp_path / "generator-half"
    (folder / "STOP-224.json").write_text(
        json.dumps({"step": 224, "reason": "qualified finished-text integrity failure"})
    )
    assert (
        select_rate(tmp_path, ("stock", "generator-half"))["winner"] == "generator-half"
    )
