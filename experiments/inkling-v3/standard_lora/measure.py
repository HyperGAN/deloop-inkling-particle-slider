"""Replay a standalone PEFT model or the fixed-strength two-pass particle teacher.

Writes predictions before scoring and can continue an interrupted panel. The
default LoRA path never imports plora.py. The optional timed test changes only
the LoRA scales on pass two. All four-choice tasks require one next token.
"""

import argparse
import hashlib
import json
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic

import inkling_deloop as ink
import standard_lora as regular
import torch
from torch.nn import functional as F

from study_utils import check, column, keys, load, ordered, questions, record, sha

EASY_SHA = "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"
STRENGTHS = {
    "one": [1.0],
    "two": [1.0, 1.0],
    "three": [1.0, 1.0, 1.0],
    "late": [0.0, 1.5],
    "source": [0.5, 0.5],
}
PANELS = {"validation": 247, "pooled": 942, "easy": 256}


def get_panel(where, file, name):
    digests = {
        "pooled": ink.SPEC["arc_sha256"]["test"],
        "validation": ink.SPEC["arc_sha256"]["validation"],
        "easy": EASY_SHA,
    }
    samples = questions(file, column(where / "mini" / (name + ".csv")), digests[name])
    check(len(samples) == PANELS[name], "Panel size changed")
    return samples


def digest(rows):
    raw = json.dumps(
        [[r["id"], *r["logits"]] for r in rows], separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode()).hexdigest()


@contextmanager
def manual(base, factors, scales):
    """Independent reference from the two static matrices, before PEFT injection."""
    with ink.configured(base, passes=len(scales), strength=0), ExitStack() as stack:
        counter = {k: 0 for k in regular.HOSTS}

        def hook(name):
            a, b = keys(name)

            def apply(module, args, result):
                value = scales[counter[name] % len(scales)]
                counter[name] += 1
                delta = F.linear(F.linear(args[0].float(), factors[a]), factors[b])
                return (result + delta * value).to(result.dtype)

            return apply

        for name in regular.HOSTS:
            stack.enter_context(
                base.get_submodule(name).register_forward_hook(hook(name))
            )
        yield
        check(
            all(c == len(scales) for c in counter.values()),
            "Missing PEFT reference host",
        )


def scope(model, key):
    if key == "late":
        return regular.second_only(model)
    return regular.configured(model, len(STRENGTHS[key]))


def qualify(base, source, probe):
    """Check off, direct matrix application and actual PEFT on all schedules."""
    bare = {}
    expected = {}
    factors = regular.factors(base, source)
    for d in range(1, 4):
        with ink.configured(base, passes=d, strength=0):
            bare[d] = ink.last_logits(base, probe).clone()
    for key in ("one", "two", "three", "late"):
        with manual(base, factors, STRENGTHS[key]):
            expected[key] = ink.last_logits(base, probe).clone()
    model = regular.attach(base, source)
    check(
        "plora" not in sys.modules and "particle_sliders" not in sys.modules,
        "The standalone baseline must not import the particle runtime",
    )
    with regular.disabled(model):
        for d, target in bare.items():
            with regular.configured(model, d):
                check(
                    torch.equal(ink.last_logits(model, probe), target),
                    "PEFT off changed the base",
                )
    for key, ref in expected.items():
        depth = len(STRENGTHS[key])
        check(not torch.equal(ref, bare[depth]), "LoRA has no effect")
        with scope(model, key), ExitStack() as stack:
            counts = [0] * 24

            def tick(i, counts=counts):
                def hit(*args):
                    counts[i] += 1

                return hit

            for i, layer in enumerate(base.model.layers):
                stack.enter_context(layer.register_forward_hook(tick(i)))
            current = ink.last_logits(model, probe)
            check(
                torch.equal(current, ref),
                f"PEFT mismatch for {key}: {(current - ref).abs().max().item()}",
            )
            check(counts == [1] * 6 + [depth] * 12 + [1] * 6, "Extra loop traversal")
    with ordered(base):
        for key, ref in expected.items():
            with scope(model, key):
                check(
                    torch.equal(ink.last_logits(model, probe), ref),
                    "Expert path changed scores",
                )
    check(
        all(base.get_submodule(k).scaling == {"default": 1.0} for k in regular.HOSTS),
        "Leaked scaling",
    )
    n = bare[1].numel()
    checks = {
        "zero_logits": 3 * n,
        "direct_logits": 4 * n,
        "ordered_logits": 4 * n,
        "hosts": len(regular.HOSTS),
        "particle_runtime": False,
    }
    print("PEFT checks", checks, flush=True)
    return model, checks


def measure(model, tok, rows, location):
    location.mkdir(exist_ok=True, parents=True)
    start = monotonic()
    outputs = []
    for i, (qid, prompt, options) in enumerate(rows):
        f = location / f"{i:04d}.json"
        if not f.exists():
            label, logits = ink.answer(model, tok, prompt, options)
            record(f, {"id": qid, "choice": label, "logits": logits})
        out = load(f)
        scores = out["logits"]
        check(
            out["id"] == qid
            and len(scores) == 4
            and ink.LETTERS[scores.index(max(scores))] == out["choice"],
            "Inconsistent question or choice",
        )
        outputs.append(out)
        n = i + 1
        if n in {round(len(rows) * x / 4) for x in range(1, 5)}:
            print(
                location.parent.name,
                location.name,
                n,
                "/",
                len(rows),
                round(monotonic() - start, 1),
                "s",
                flush=True,
            )
    record(location / "sealed.json", {"n": len(rows), "logits_sha256": digest(outputs)})


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "validation", "test", "easy", "evidence", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=tuple(STRENGTHS),
        default=["one", "two", "three", "late"],
    )
    p.add_argument(
        "--panels",
        nargs="+",
        choices=tuple(PANELS),
        default=["validation", "pooled", "easy"],
    )
    args = p.parse_args()
    source = args.modes == ["source"]
    check(
        source or (args.adapter and "source" not in args.modes),
        "Run source and standard LoRA separately",
    )
    files = {"validation": args.validation, "pooled": args.test, "easy": args.easy}
    allrows = {
        name: get_panel(args.evidence, files[name], name)
        for name in set(args.panels) | {"validation"}
    }
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    base, tok = ink.load_base(args.base)
    probe = ink.encode_question(tok, *allrows["validation"][0][1:])[0]
    if source:
        import plora

        model = base
        state = plora.load_adapter(base)

        def configured(key):
            return plora.configured(base, state, STRENGTHS[key])

        with configured("source"):
            ref = ink.last_logits(base, probe)
        with ordered(base), configured("source"):
            check(
                torch.equal(ref, ink.last_logits(base, probe)),
                "Source dispatch mismatch",
            )
        info = {"source": plora.DIGEST, "probe": ref.numel()}
    else:
        import peft

        model, info = qualify(base, args.adapter, probe)
        info["peft"] = peft.__version__
        info["files"] = {
            name: sha(args.adapter / name)
            for name in ("adapter_config.json", "adapter_model.safetensors")
        }

        def configured(key):
            return scope(model, key)

    info.update(
        base=ink.SPEC["base_sha256"][ink.SHARD],
        runner=sha(__file__),
        loader=sha(regular.__file__),
        schedules=STRENGTHS,
    )
    record(out / "checked.json", info)
    with ordered(base):
        for key in args.modes:
            for name in args.panels:
                if name == "validation" and key not in ("one", "source"):
                    continue
                with configured(key):
                    measure(model, tok, allrows[name], out / name / key)
    print("PASS", args.modes, flush=True)


if __name__ == "__main__":
    main()
