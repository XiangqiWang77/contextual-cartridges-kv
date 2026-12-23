"""A cartridge is one pair of ordinary [1, kv_heads, slots, dim] tensors per layer."""

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from transformers import DynamicCache


class HostCache(DynamicCache):
    """No-grad prefill and decoding. Persist history on CPU, stage one layer at a time."""

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        k, v = super().update(key_states.cpu(), value_states.cpu(), layer_idx, cache_kwargs)
        return k.to(key_states), v.to(value_states)


class Cartridge(nn.Module):
    def __init__(self, pairs, next_position: int, family: str):
        super().__init__()
        self.next_position = next_position
        self.family = family
        self.keys = nn.ParameterList()
        self.values = nn.ParameterList()
        shape = None
        for key, value in pairs:
            if (
                key.ndim != 4
                or key.size(0) != 1
                or key.shape != value.shape
                or not key.is_floating_point()
                or not value.is_floating_point()
                or (shape is not None and key.shape != shape)
            ):
                raise ValueError("Expected uniform floating-point KV pairs")
            shape = key.shape
            self.keys.append(nn.Parameter(key.detach()))
            self.values.append(nn.Parameter(value.detach()))
        if not shape or not self.slots or self.next_position < self.slots:
            raise ValueError("Empty cache or invalid continuation position")

    @property
    def slots(self):
        return self.keys[0].size(2)

    def validate(self, model):
        cfg = model.config
        expected = (
            1,
            cfg.num_key_value_heads,
            self.slots,
            getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
        )
        if (
            self.family != cfg.model_type
            or len(self.keys) != cfg.num_hidden_layers
            or self.keys[0].shape != expected
        ):
            raise ValueError("Cache and model architectures differ")

    def as_cache(self, model, *, cpu_offload=False):
        """Each call gets a fresh mutable container. Casting preserves gradients."""
        self.validate(model)
        cache = HostCache() if cpu_offload else DynamicCache()
        device = "cpu" if cpu_offload else model.device
        for i, (k, v) in enumerate(zip(self.keys, self.values)):
            cache.update(k.to(device, model.dtype), v.to(device, model.dtype), i)
        return cache

    def save(self, path, dtype=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {}
        for name, tensors in (("key", self.keys), ("value", self.values)):
            for i, tensor in enumerate(tensors):
                data[f"{name}.{i}"] = tensor.detach().to(device="cpu", dtype=dtype).contiguous()
        meta = {
            "layers": str(len(self.keys)),
            "next_position": str(self.next_position),
            "family": self.family,
        }
        save_file(data, str(path), metadata=meta)

    @classmethod
    def load(cls, path):
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata()
            pairs = [
                (f.get_tensor(f"key.{i}"), f.get_tensor(f"value.{i}"))
                for i in range(int(meta["layers"]))
            ]
        return cls(pairs, int(meta["next_position"]), meta["family"])


@torch.no_grad()
def compose(parts):
    """Append independent memories without rotating or refitting their stored keys."""
    if not parts:
        raise ValueError("Provide at least one cartridge")
    first = parts[0]
    for other in parts[1:]:
        if (
            other.family != first.family
            or len(other.keys) != len(first.keys)
            or other.keys[0].shape[1::2] != first.keys[0].shape[1::2]
        ):
            raise ValueError("Incompatible cartridges")
    if len(parts) == 1:
        return first
    pairs = [
        (
            torch.cat([c.keys[i] for c in parts], dim=2),
            torch.cat([c.values[i] for c in parts], dim=2),
        )
        for i in range(len(first.keys))
    ]
    return Cartridge(
        pairs,
        max(sum(c.slots for c in parts), max(c.next_position for c in parts)),
        first.family,
    )
