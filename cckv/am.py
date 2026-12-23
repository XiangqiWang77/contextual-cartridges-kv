"""Algorithm 1, steps 1–12. Each independent prefill uses absolute RoPE positions."""

import math
from contextlib import ExitStack

import torch
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from .cache import Cartridge, HostCache


def chunk_ranges(tokenizer, ids, limit=4096):
    """Prefer a paragraph, line or sentence boundary in the final quarter of a window."""
    if not ids or not 1 <= limit <= 4096:
        raise ValueError("Need nonempty input and a chunk size in [1, 4096]")
    start = 0
    while start < len(ids):
        end = min(start + limit, len(ids))
        if end < len(ids):
            left = start + (3 * limit // 4)
            pieces = [tokenizer.decode([i]) for i in ids[left:end]]
            for endings in (("\n\n",), ("\n",), (".", "!", "?", "。", "！", "？")):
                cut = next(
                    (i for i, s in enumerate(reversed(pieces)) if s.endswith(endings)), None
                )
                if cut is not None:
                    end -= cut
                    break
        yield start, end
        start = end


def fit_head(q, k, v, keep, block=512):
    """Stack all query heads sharing this KV head. q [groups, n, d], k/v [n, d]."""
    n, dim = k.shape
    if not 1 <= keep <= n:
        raise ValueError("Invalid key count")
    if keep == n:
        # A = W and V itself has zero residual, even if W is rank deficient.
        return k, v, torch.arange(n, device=k.device)
    q = q.flatten(0, 1).float() * (dim**-0.5)
    keys, values = k.float(), v.float()
    mass = keys.new_zeros(n)
    targets = []
    # Section 3.2 uses unmasked within-chunk weights. The LM prefill remains causal.
    for rows in q.split(block):
        weights = (rows @ keys.T).softmax(dim=-1)
        mass.add_(weights.sum(dim=0))
        targets.append(weights @ values)
    idx = mass.topk(keep).indices.sort().values
    a = (q @ keys[idx].T).softmax(dim=-1)
    c = torch.cat(targets, dim=0)
    if a.is_cuda:
        # CUDA gels assumes full rank. SVD also handles repeated keys.
        fitted = torch.linalg.pinv(a, rtol=1e-6) @ c
    else:
        fitted = torch.linalg.lstsq(a, c, rcond=1e-6, driver="gelsd").solution
    return k[idx], fitted, idx


@torch.no_grad()
def prefill_chunk(model, tokens, start, keep):
    """Intercept normalized queries and the actual post-RoPE cached keys once per layer."""
    cache = DynamicCache()
    pairs = []
    captured = {}

    def remember_query(module, args, output):
        captured["query"] = output

    def project(module, args, kwargs, result):
        layer = cache.layers[module.layer_idx]
        k, v = layer.keys[0], layer.values[0]
        # Qwen normalizes per head, OLMo before the reshape. Both use half-rotation.
        q = captured.pop("query").reshape(1, len(tokens), -1, module.head_dim).transpose(1, 2)
        cos, sin = kwargs["position_embeddings"]
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        groups = q[0].chunk(k.shape[0], dim=0)
        solved = [fit_head(g, kh, vh, keep)[:2] for g, kh, vh in zip(groups, k, v)]
        pairs.append(tuple(torch.stack(t)[None].float().cpu() for t in zip(*solved)))

    with ExitStack() as stack:
        for layer in model.model.layers:
            attn = layer.self_attn
            stack.callback(attn.q_norm.register_forward_hook(remember_query).remove)
            stack.callback(attn.register_forward_hook(project, with_kwargs=True).remove)
        model.model(
            input_ids=torch.tensor([tokens], device=model.device),
            position_ids=torch.arange(start, start + len(tokens), device=model.device)[None],
            past_key_values=cache,
            use_cache=True,
        )
    if len(pairs) != model.config.num_hidden_layers:
        raise RuntimeError("Attention capture missed a decoder layer")
    return pairs


def layout(tokenizer, ids, rho, chunk_size, method, slots=None):
    """Plan exact rounded block budgets before allocating or prefilling a cache."""
    if not ids or not 0 < rho <= 1 or not 1 <= chunk_size <= 4096:
        raise ValueError("Need nonempty input, 0 < rho <= 1 and chunk size in [1, 4096]")
    if method == "first":
        length = math.ceil(rho * len(ids)) if slots is None else slots
        if not 1 <= length <= len(ids):
            raise ValueError("First-k needs at least k source tokens")
        return [(0, length, length)]
    if method != "am" or slots is not None:
        raise ValueError("Expected AM or First-k. Fixed slot counts require First-k")
    return [
        (i, j, math.ceil(rho * (j - i))) for i, j in chunk_ranges(tokenizer, ids, chunk_size)
    ]


@torch.no_grad()
def initialize(
    model,
    tokenizer,
    document,
    rho=0.1,
    chunk_size=4096,
    method="am",
    *,
    slots=None,
    cpu_offload=False,
):
    if model.config.model_type not in {"qwen3", "olmo3"} and not (
        method == "first" and model.config.model_type == "llama"
    ):
        raise ValueError("AM projection supports Qwen3 and OLMo3")
    model.eval().requires_grad_(False)
    ids = tokenizer.encode(document, add_special_tokens=False)
    blocks = layout(tokenizer, ids, rho, chunk_size, method, slots)
    if method == "first":
        length = blocks[0][2]
        cache = HostCache() if cpu_offload else DynamicCache()
        # Preserve inter-block attention. Bound the query axis even for long First-k.
        for start in range(0, length, chunk_size):
            stop = min(start + chunk_size, length)
            model.model(
                input_ids=torch.tensor([ids[start:stop]], device=model.device),
                position_ids=torch.arange(start, stop, device=model.device)[None],
                past_key_values=cache,
                use_cache=True,
            )
        return Cartridge(
            [(s.keys.cpu().float(), s.values.cpu().float()) for s in cache.layers],
            length,
            model.config.model_type,
        )
    # Write directly into the final host buffers. Avoid a second full-sized cat.
    total = sum(k for _, _, k in blocks)
    pairs = []
    offset = 0
    for i, j, keep in blocks:
        chunk = prefill_chunk(model, ids[i:j], i, keep)
        if not pairs:
            pairs = [
                tuple(t.new_empty((1, t.shape[1], total, t.shape[-1])) for t in pair)
                for pair in chunk
            ]
        for dest, src in zip(pairs, chunk, strict=True):
            for buf, values in zip(dest, src, strict=True):
                buf[:, :, offset : offset + keep, :].copy_(values)
        offset += keep
    return Cartridge(pairs, len(ids), model.config.model_type)
