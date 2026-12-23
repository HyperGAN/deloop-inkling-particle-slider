"""Check the full PLoRA and its PEFT distillation without loading Inkling."""

import argparse
import hashlib
import json
from pathlib import Path

from safetensors import safe_open

ROOT = Path(__file__).resolve().parent


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def compare(source, adapter):
    """Compare raw factor bytes, with no model or tensor arithmetic."""
    expected = set()
    parameters = 0
    targets = []
    for i in range(6, 18):
        for role in ("q", "o"):
            teacher = f"projections.layer_{i}_{role}_proj"
            host = f"model.layers.{i}.self_attn.{role}_proj.linear"
            targets.append(host)
            for factor, side in [("A", "down"), ("B", "up")]:
                name = f"base_model.model.{host}.lora_{factor}.weight"
                expected.add(name)
                value = adapter.get_tensor(name)
                previous = source.get_tensor(f"{teacher}.{side}.weight")
                axis = 0 if factor == "A" else 1
                check(
                    value.shape == previous.shape
                    and value.ndim == 2
                    and value.shape[axis] == 16
                    and value.dtype == previous.dtype == "float32",
                    f"Different shape, rank or dtype at {host}",
                )
                same = value.tobytes() == previous.tobytes()
                if factor == "A":
                    check(not same, f"Unchanged input projection at {host}")
                else:
                    check(same, f"Changed output projection at {host}")
                parameters += value.size
    check(set(adapter.keys()) == expected, "Expected only 48 A and B tensors")
    return targets, parameters


def verify(particle, folder):
    meta = read(ROOT / "plora.json")
    fit = read(ROOT / "evaluation/standard_lora/distillation.json")
    check(
        sha(particle) == fit["source_sha256"] == meta["sha256"],
        "Use the published full PLoRA",
    )
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        check(sha(folder / name) == fit["files"][name], f"Changed {name}")
    cfg = read(folder / "adapter_config.json")
    with (
        safe_open(particle, framework="numpy") as source,
        safe_open(folder / "adapter_model.safetensors", framework="numpy") as adapter,
    ):
        check(
            len(source.keys()) == meta["tensors"] == 272, "Source tensor count changed"
        )
        targets, n = compare(source, adapter)
    check(
        cfg["peft_type"] == "LORA"
        and cfg["target_modules"] == targets
        and cfg["lora_alpha"] == cfg["r"] == fit["rank"] == 16
        and n == fit["parameters"] == 2064384,
        "Unexpected PEFT configuration or parameter count",
    )
    print("Matched the released PLoRA, PEFT configuration and LoRA weight hashes.")
    print("24 changed down-projections, 24 byte-identical up-projections.")
    print(f"{n:,} parameters in 48 ordinary LoRA tensors. No extra tensors.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plora", type=Path, default=ROOT / "deloop-inkling-mini.safetensors"
    )
    parser.add_argument("--lora", type=Path, default=ROOT / "standard-lora")
    args = parser.parse_args()
    verify(args.plora, args.lora)


if __name__ == "__main__":
    main()
