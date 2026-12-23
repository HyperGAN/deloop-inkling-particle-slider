"""Complete the attention-only PLoRA comparison at matched strengths.

Reuses archived one-pass, three-pass and second-pass-only results. Captures
the missing fixed two-pass and validation answers without the answer keys.
"""

import argparse
from pathlib import Path

import attention_only
import inkling_deloop as ink
import plora
import torch

from measure import get_panel, measure
from study_utils import check, load, ordered, record, sha


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "test", "validation", "easy", "evidence", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    which = {"validation": a.validation, "pooled": a.test, "easy": a.easy}
    panels = {k: get_panel(a.evidence, path, k) for k, path in which.items()}
    model, tok = ink.load_base(a.base)
    state = plora.load_adapter(model)
    probe = ink.encode_question(tok, *panels["validation"][0][1:])[0]
    archived = load(a.evidence / "passes/scores.json")
    check(archived["adapter_sha256"] == plora.DIGEST, "Different PLoRA")

    def last(depth):
        with attention_only.configured(model, state, [0.5] * depth) as calls:
            output = ink.last_logits(model, probe).clone()
        check(
            calls
            == {
                "layers": 12 * depth,
                "native": 12 * (depth - 1),
                "q": 12 * depth,
                "o": 12 * depth,
            },
            "Unexpected attention calls",
        )
        return output

    refs = {d: last(d) for d in (1, 2)}
    a.out.mkdir(exist_ok=True, parents=True)
    with ordered(model):
        check(all(torch.equal(last(d), v) for d, v in refs.items()), "Dispatch differs")
        record(
            a.out / "checked.json",
            {
                "source": plora.DIGEST,
                "base": ink.SPEC["base_sha256"][ink.SHARD],
                "strengths": {
                    "validation": [0.5],
                    "pooled": [0.5, 0.5],
                    "easy": [0.5, 0.5],
                },
                "dispatch_checks": sum(v.numel() for v in refs.values()),
                "script": sha(__file__),
                "predicted_messages": False,
                "learned_gates": False,
            },
        )
        for panel, queries in panels.items():
            depth = 1 if panel == "validation" else 2
            folder = a.out / panel / str(depth)
            needed = sum(
                not (folder / f"{i:04d}.json").exists() for i in range(len(queries))
            )
            if needed:
                with attention_only.configured(model, state, [0.5] * depth) as counts:
                    measure(model, tok, queries, folder)
                check(
                    counts["q"] == counts["o"] == needed * depth * 12,
                    "Missed a projection",
                )
            else:
                measure(model, tok, queries, folder)
    print("PASS matched attention-only", flush=True)


if __name__ == "__main__":
    main()
