"""Model construction helpers: the tiny CPU toy and the declared target.

The toy model is a small randomly-initialised Llama decoder.  It exists so
the whole deloop pipeline -- wrap, harvest, distil, evaluate -- is verifiable
on CPU with no downloads and no GPU.  It proves the *machinery*; it says
nothing about real models.  Real targets are declared in ``configs/`` and
loaded with :func:`load_declared`.
"""
from __future__ import annotations

import torch
from torch import nn


def build_tiny_model(
    seed: int = 0,
    vocab_size: int = 128,
    hidden_size: int = 64,
    num_layers: int = 8,
    num_heads: int = 4,
    intermediate_size: int = 128,
) -> nn.Module:
    """A tiny LlamaForCausalLM with fixed-seed random weights."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        max_position_embeddings=512,
        sliding_window=None,
        attn_implementation="eager",
    )
    model = LlamaForCausalLM(config)
    model.eval()
    return model


def make_batches(
    seed: int, n: int, length: int, vocab_size: int, low: int = 3
) -> list[torch.Tensor]:
    """Deterministic pseudo-prompt token-id batches (hermetic: no tokenizer).

    Ids are drawn from ``[low, vocab_size)`` so the toy's special tokens stay
    out of the calibration stream.
    """
    generator = torch.Generator().manual_seed(seed)
    return [
        torch.randint(low, vocab_size, (length,), generator=generator) for _ in range(n)
    ]


def load_declared(model_id: str, revision: str | None = None) -> nn.Module:
    """Load a declared real target from Hugging Face (not used by the toy).

    Real Inkling weights ship in packed formats served by the house native
    runtime; see the README run plan for how the declared target is wired.
    """
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision)
    model.eval()
    return model


def freeze(model: nn.Module) -> nn.Module:
    """Freeze every base-model parameter (the slider is the only student)."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model
