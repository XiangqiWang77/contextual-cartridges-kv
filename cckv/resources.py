"""Weight-free capacity planning and runtime checks for a single frozen backbone."""

import json
import math
import os
from pathlib import Path

import torch
import transformers

from . import am, lm


def visible_slots(cfg, slots):
    """A local query at position slots can see at most window-1 earlier keys."""
    kinds = getattr(cfg, "layer_types", None) or ["full_attention"] * cfg.num_hidden_layers
    if len(kinds) != cfg.num_hidden_layers:
        raise ValueError("Invalid layer count")
    widths = []
    for kind in kinds:
        if kind == "sliding_attention":
            if not getattr(cfg, "sliding_window", None) or cfg.sliding_window < 2:
                raise ValueError("Expected a sliding window of at least two")
            widths.append(min(slots, cfg.sliding_window - 1))
        elif kind == "full_attention":
            widths.append(slots)
        else:
            raise ValueError(f"Unsupported attention type {kind}")
    return widths


def state_bytes(cfg, slots, offload, training=True):
    """FP32 K and V, their gradients, and two Adam moments. Excludes temporaries."""
    if slots < 1:
        raise ValueError("Expected positive slots")
    dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    per_layer_slot = 2 * cfg.num_key_value_heads * dim * 4
    master = cfg.num_hidden_layers * slots * per_layer_slot
    active = sum(visible_slots(cfg, slots)) * per_layer_slot if offload else master
    grad = active if training else 0
    return {
        "slots": slots,
        "layers": cfg.num_hidden_layers,
        "kv_heads": cfg.num_key_value_heads,
        "head_dim": dim,
        "fp32_master": master,
        "gradients": grad,
        "adam_moments": 2 * grad,
        "state_total": master + 3 * grad,
        "dense_training_total": 4 * master,
        "state_location": "cpu" if offload or not training else "model_device",
        "excludes": [
            "backbone",
            "targets",
            "activations",
            "masks",
            "transfer_buffers",
            "optimizer_workspace",
            "initialization_and_export_workspace",
        ],
    }


def position_info(cfg, next_position, extra, policy):
    if extra < 0:
        raise ValueError("Negative position budget")
    limit = cfg.max_position_embeddings
    return {
        "policy": policy,
        "next_position": next_position,
        "max_position_embeddings": limit,
        "last_position_upper_bound": next_position + extra - 1,
        "outside_config": next_position + extra > limit,
        "rope_theta": getattr(cfg, "rope_theta", None),
        "rope_scaling": getattr(cfg, "rope_scaling", None),
        "sliding_window": getattr(cfg, "sliding_window", None),
        "layer_types": getattr(cfg, "layer_types", None),
    }


def check_positions(info):
    if info["outside_config"] and info["policy"] != "extrapolate":
        raise ValueError(
            f"Position budget reaches {info['last_position_upper_bound']} with "
            f"max_position_embeddings={info['max_position_embeddings']}. "
            "Use --positions extrapolate to allow out-of-range absolute RoPE positions."
        )


def host_limit():
    limits = []
    try:
        limits.append(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        pass
    for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            limits.append(int(Path(name).read_text()))
        except (ValueError, OSError):
            pass
    return min((n for n in limits if n > 0), default=None)


def runtime(model, offload):
    cuda = model.device.type == "cuda"
    info = {
        "device": str(model.device),
        "dtype": str(model.dtype),
        "strategy": "single_device",
        "cpu_offload": offload,
        "sharded": False,
        "host_limit_bytes": host_limit(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda if cuda else None,
        "attention": model.config._attn_implementation,
    }
    rotary = getattr(model.model, "rotary_embs", None)
    if rotary is not None:
        info["rope_by_layer_type"] = {k: v.rope_type for k, v in rotary.items()}
    if cuda:
        free, total = torch.cuda.mem_get_info(model.device)
        info.update(
            gpu=torch.cuda.get_device_name(model.device),
            gpu_total_bytes=total,
            gpu_free_before_init_bytes=free,
        )
    return info


def check_memory(state, device):
    host = state["state_location"] == "cpu" or "gpu_total_bytes" not in device
    required = state["state_total"] if host else state["fp32_master"]
    if device["host_limit_bytes"] and required > device["host_limit_bytes"]:
        raise MemoryError(f"Host allocation needs at least {required} bytes before workspace")
    if not host and state["state_total"] > device["gpu_free_before_init_bytes"]:
        raise MemoryError(
            "FP32 KV and Adam state alone exceed free GPU memory. "
            "Check cckv plan --cpu-offload for host requirements."
        )


def position_args(parser):
    parser.add_argument(
        "--positions",
        choices=("strict", "extrapolate"),
        default="strict",
        help="allow extrapolation only by explicit request",
    )
    parser.add_argument(
        "--cpu-offload", action="store_true", help="keep KV on CPU and stage a layer at a time"
    )


def add_command(commands):
    p = commands.add_parser("plan", help="estimate KV and Adam bytes without loading weights")
    p.add_argument("--model", default=lm.OLMO)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--document", type=Path, help="exact tokenizer and chunk rounding")
    src.add_argument("--tokens", type=int, help="global rounding lower bound for AM")
    p.add_argument("--init", choices=("am", "first"), default="am")
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--rho", type=float, default=0.1)
    budget.add_argument("--slots", type=int)
    p.add_argument("--chunk-size", type=int, default=4096)
    p.add_argument("--pack", type=int, default=2048)
    position_args(p)


def plan(args):
    if not 0 < args.rho <= 1 or not 1 <= args.chunk_size <= 4096 or args.pack < 1:
        raise ValueError("Invalid budget, pack or chunk size")
    cfg = transformers.AutoConfig.from_pretrained(args.model)
    if args.document:
        tok = transformers.AutoTokenizer.from_pretrained(args.model)
        ids = tok.encode(args.document.read_text(encoding="utf-8"), add_special_tokens=False)
        n = len(ids)
        blocks = am.layout(tok, ids, args.rho, args.chunk_size, args.init, args.slots)
        slots = sum(k for _, _, k in blocks)
    else:
        n = args.tokens
        slots = args.slots if args.slots is not None else math.ceil(args.rho * n)
        if not 1 <= slots <= n or (args.slots is not None and args.init != "first"):
            raise ValueError("Check the token count and First-k slot budget")
    position = n if args.init == "am" else slots
    print(
        json.dumps(
            {
                "model": args.model,
                "source_tokens": n,
                "init": args.init,
                "slot_count": "lower_bound" if args.tokens and args.init == "am" else "exact",
                "state_bytes": state_bytes(cfg, slots, args.cpu_offload),
                "positions": position_info(cfg, position, args.pack, args.positions),
            }
        )
    )
