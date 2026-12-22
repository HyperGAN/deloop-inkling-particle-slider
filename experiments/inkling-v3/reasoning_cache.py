"""Cache exact native T1/T3 states at all tokens of disjoint ARC training prompts."""

import argparse
import hashlib
from pathlib import Path

import torch
from arc_benchmark import encode
from empf_band import capture_prompt
from empf_tokens import stack_states
from run_empf import MASTER, guard, read, runtime

from deloop_inkling.native_inkling import BAND, capture, save, set_passes, write_json


def centered(logits, labels):
    values = logits[0, -1, list(labels)].float()
    return (values - values.mean()).reshape(1, -1)


@torch.no_grad()
def cache(rt, root):
    corpus = root / "data/teacher-prompts.json"
    split = read(corpus)
    dest = root / "data/native-pairs"
    dest.mkdir(exist_ok=True)
    signature = dict(
        model=MASTER,
        corpus_sha256=hashlib.sha256(corpus.read_bytes()).hexdigest(),
        prompts=480,
        teacher_passes=3,
        student_passes=1,
        band=list(BAND),
        format="original ARC-24 chat template and native A–D token IDs",
    )
    manifest = dest / "manifest.json"
    if manifest.exists() and read(manifest) != signature:
        raise ValueError("cache signature mismatch")
    write_json(manifest, signature)
    for i, row in enumerate(split["train"] + split["probe"]):
        path = dest / f"{i:03}.pt"
        if path.exists():
            continue
        if i % 16 == 0:
            guard(rt.device)
        ids, labels = encode(rt.tokenizer, row)
        ids = ids.to(rt.device)
        item = dict(question_id=row["id"], ids=ids[0].tolist(), labels=labels)
        for depth, tag in ((1, "neutral"), (3, "target")):
            set_passes(rt.model, depth)
            with capture(rt.model) as (states, counts):
                logits = rt.model(
                    input_ids=ids, use_cache=False, logits_to_keep=1
                ).logits
            if counts != dict.fromkeys(BAND, depth):
                raise ValueError("wrong native loop count")
            item[tag] = stack_states(states).contiguous()
            item[tag + "_margins"] = centered(logits, labels)
        # Reuse the trusted product's band-prefix replay for the hidden-only trials.
        neutral, entry = capture_prompt(rt, ids, 1)
        if not torch.equal(neutral, item["neutral"][-1].reshape(1, -1).float()):
            raise ValueError("plain T1 native states differ")
        item["entry"] = entry
        save(path, item)
        if (i + 1) % 48 == 0:
            print("native pairs", i + 1, "/480", flush=True)
    write_json(dest / "complete.json", signature)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    cache(runtime(), args.root)
