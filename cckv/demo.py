"""Deterministic, download-free sanity check with real attention and synthetic tokens."""

import tempfile
from pathlib import Path

import torch
from transformers import Olmo3Config, Olmo3ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from .am import initialize
from .cache import Cartridge
from .distill import train
from .lm import answer
from .study import Study


class ByteTokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode("utf-8"))

    def decode(self, ids, **kwargs):
        return bytes(ids).decode("utf-8", errors="replace")


def tiny(family):
    common = {
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 64,
        "head_dim": 8,
        "max_position_embeddings": 512,
        "vocab_size": 256,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    if family == "olmo3":
        cfg = Olmo3Config(
            **common, sliding_window=32, layer_types=["sliding_attention", "full_attention"]
        )
        return Olmo3ForCausalLM(cfg).eval()
    return Qwen3ForCausalLM(Qwen3Config(**common)).eval()


def demo(family):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    tok, lm = ByteTokenizer(), tiny(family)
    item = Study("Cycle volume?", "75 liters", "Each cycle uses 75 liters.")
    document = "A new drip line replaced the sprinkler. " + item.evidence
    cache = initialize(lm, tok, document, rho=0.2, chunk_size=32)
    history = train(lm, tok, cache, [item], steps=12, pack=64, lr=0.002)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "demo.safetensors"
        cache.save(path)
        restored = Cartridge.load(path)
        assert all(torch.equal(k, v) for k, v in zip(cache.parameters(), restored.parameters()))
        answer(lm, tok, restored, item.question, limit=3)
    if history[-1] >= history[0]:
        raise RuntimeError("Expected the same-batch distillation loss to decrease")
    return {
        "model": family,
        "source_tokens": len(document),
        "slots": cache.slots,
        "loss_start": history[0],
        "loss_end": history[-1],
        "roundtrip": True,
    }
