"""Decompose the selected adapter's latent error into a shared shift and question variation."""

import argparse
from pathlib import Path

import torch
from empf_band import band_response
from run_empf import guard, read, runtime
from run_reasoning_screen import bridge_count, digest
from run_token_screen import RATE
from search_decision_gain import probe_data

from deloop_inkling.native_inkling import BAND, set_passes, write_json
from deloop_inkling.train import load_checkpoint


def decompose(residual):
    residual = residual.to(torch.float64)
    mean = residual.mean(0, keepdim=True)
    total = residual.square().mean((0, 2))
    shared = mean.square().mean((0, 2))
    varying = (residual - mean).square().mean((0, 2))
    if not torch.allclose(total, shared + varying, rtol=1e-8, atol=1e-10):
        raise ValueError("latent error did not decompose")
    return dict(
        total=total.mean().item(),
        shared=shared.mean().item(),
        varying=varying.mean().item(),
        layers={
            str(i): dict(total=t.item(), shared=s.item(), varying=v.item())
            for i, t, s, v in zip(BAND, total, shared, varying, strict=True)
        },
    )


@torch.no_grad()
def replay(rt, records, slider=None):
    from contextlib import nullcontext

    with slider.scaled(1.0) if slider is not None else nullcontext():
        residual = torch.stack(
            [
                (band_response(rt, entry).reshape(len(BAND), -1) - teacher).cpu()
                for _, entry, teacher in records
            ]
        )
    return decompose(residual)


def run(root, generic):
    chosen = read(root / "selection.json")["winner"]
    if bridge_count(chosen) != 1:
        raise ValueError(
            "the recorded comparison uses a single particle-bridge iteration"
        )
    native = root / (chosen + "--" + RATE)
    control = generic / read(generic / "owner-selection.json")["winner"]
    rt = runtime()
    set_passes(rt.model, 1)
    records = probe_data(rt, root)
    results = {"Plain T1": replay(rt, records)}
    raw_hashes = {}
    cases = [
        ("Generic at 112", control, 112, "generic-112"),
        *[
            (f"Answer-position at {tick}", native, tick, f"{chosen}-{tick}")
            for tick in (112, 200, 224)
        ],
    ]
    for name, folder, step, known in cases:
        guard(rt.device)
        raw = folder / f"RAW-{step}.pt"
        sha = digest(raw)
        if sha != read(folder / f"fidelity-{step}.json")["raw_sha256"]:
            raise ValueError("checkpoint does not match its fidelity record")
        slider, _ = load_checkpoint(raw, tower=rt.model.model)
        try:
            value = replay(rt, records, slider)
        finally:
            slider.close()
        expect = root / f"probe-{known}.json"
        if (
            expect.exists()
            and abs(value["total"] - read(expect)["mean_band_mse"]) > 1e-7
        ):
            raise ValueError("the cached band did not match the established probe")
        results[name] = value
        raw_hashes[name] = sha
        print(name, value["total"], value["shared"], value["varying"], flush=True)
    write_json(
        root / "question-residual.json",
        dict(
            items=[r[0] for r in records],
            raw_sha256=raw_hashes,
            scale=1.0,
            shared="squared mean student-minus-teacher error across examples, at each native layer",
            varying="mean squared deviations from the per-layer mean error across examples",
            results=results,
        ),
    )
    lines = [
        "# Where the answer-position latent error fell",
        "",
        "This analysis uses the same 32 reserved questions and 12 native loop layers as the screen. Shared error is the squared average student-minus-teacher difference. Question-varying error is the residual after removing that average.",
        "",
        "| Frozen configuration | Total MSE | Shared error | Question-varying error |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r['total']:.4f} | {r['shared']:.4f} | {r['varying']:.4f} |"
        )
    lines += [
        "",
        "[Per-layer decomposition and frozen checkpoint hashes](question-residual.json)",
    ]
    path = root / "QUESTION-RESIDUAL.md"
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("generic", type=Path)
    a = p.parse_args()
    run(a.root, a.generic)
