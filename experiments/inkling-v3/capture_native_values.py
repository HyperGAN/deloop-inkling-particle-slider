"""Cache the value vectors that native Inkling attention reads on its last pass."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from activation_prefix import prepare_prefix
from reasoning_teacher import records_from_cache
from run_empf import guard, read, runtime

from deloop_inkling.native_inkling import (
    BAND,
    MASTER,
    capture,
    save,
    set_passes,
    write_json,
)

VALUE_WIDTH = 1024


class BandValueCapture:
    def __init__(self, tower):
        self.tower = tower
        self.values = {}
        self.counts = dict.fromkeys(BAND, 0)
        self.hooks = ExitStack()

    def __enter__(self):
        for i in BAND:

            def remember(module, args, value, index=i):
                self.counts[index] += 1
                self.values[index] = value

            self.hooks.enter_context(
                self.tower.layers[i].self_attn.v_proj.register_forward_hook(remember)
            )
        return self

    def __exit__(self, *exc):
        return self.hooks.__exit__(*exc)

    def coordinates(self, passes):
        if self.counts != dict.fromkeys(BAND, passes):
            raise ValueError("wrong number of native value projections")
        values = [self.values[i][0].transpose(0, 1).flatten(1) for i in BAND]
        if not all(
            v.shape == values[0].shape and v.shape[-1] == VALUE_WIDTH for v in values
        ):
            raise ValueError("unexpected native value vector width")
        return torch.stack(values, dim=1)


class AfterBand(Exception):
    """Stop after the native loop returns and before decoding layer 18."""


def at_suffix(module, args):
    raise AfterBand


@torch.no_grad()
def collect(rt, records, *, shortened):
    phases = ((1, "neutral"), (3, "target"))
    for r in records:
        key = r["question_id"]
        ids = rt.tensor(r["ids"])
        views = {}
        for passes, field in phases:
            set_passes(rt.model, passes)
            with (
                ExitStack() as hooks,
                BandValueCapture(rt.model.model) as v,
                capture(rt.model) as (states, counts),
            ):
                if shortened:
                    hooks.enter_context(
                        rt.model.model.layers[BAND.stop].register_forward_pre_hook(
                            at_suffix
                        )
                    )
                try:
                    rt.model(input_ids=ids, use_cache=False, logits_to_keep=1)
                except AfterBand:
                    if not shortened:
                        raise
                else:
                    if shortened:
                        raise RuntimeError(
                            "capture did not stop at the native loop exit"
                        )
                expected = r[field][:, -1, :]
                if counts != dict.fromkeys(BAND, passes) or not torch.equal(
                    states[BAND.stop - 1][0].cpu(), expected
                ):
                    raise ValueError(
                        "native value capture disagrees with frozen final-pass hidden states"
                    )
                views[field] = v.coordinates(passes).contiguous().cpu()
        yield {"id": key, **views}


def run(source, root, *, qualify_only):
    records, identity = records_from_cache(source)
    rt = runtime()
    if rt.identity["files"]["model-00001-of-00001.safetensors"] != MASTER:
        raise ValueError("wrong base weights")
    prefix = prepare_prefix(rt, records, ())
    if qualify_only:
        probes = [records[0], records[120]]
        full = list(collect(rt, probes, shortened=False))
        prefix.enter()
        short = list(collect(rt, probes, shortened=True))
        if any(
            a["id"] != b["id"]
            or any(not torch.equal(a[k], b[k]) for k in ("target", "neutral"))
            for a, b in zip(full, short, strict=True)
        ):
            raise ValueError(
                "cached prefix or skipped suffix changed native value targets"
            )
        write_json(
            root / "qualification.json",
            dict(
                exact=True,
                full_match_items=len(probes),
                master_sha256=MASTER,
                corpus_sha256=identity,
                layers=list(BAND),
                width=VALUE_WIDTH,
                positions="every native input token",
                observed_at="post-convolution and native value RMS, before attention",
            ),
        )
        return
    proof = read(root / "qualification.json")
    if (
        not proof["exact"]
        or proof["corpus_sha256"] != identity
        or proof["master_sha256"] != MASTER
    ):
        raise ValueError("missing exact native value qualification")
    dest = root / "data/values"
    dest.mkdir(parents=True, exist_ok=True)
    prefix.enter()
    prefix.keep_training_prefix_only()
    for i, r in enumerate(records):
        path = dest / f"{i:03}.pt"
        if not path.exists():
            guard(rt.device)
            (sample,) = collect(rt, [r], shortened=True)
            save(path, sample)
        if (i + 1) % 48 == 0:
            print("Native T1 and T3 value pairs", i + 1, "/", len(records), flush=True)
    write_json(
        dest / "complete.json",
        dict(
            corpus_sha256=identity,
            rows=len(records),
            native_value_width=VALUE_WIDTH,
            model=MASTER,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--qualify-only", action="store_true")
    a = p.parse_args()
    run(a.source, a.root, qualify_only=a.qualify_only)
