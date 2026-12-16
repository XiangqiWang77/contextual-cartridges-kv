"""Bounded-teacher distillation on answer positions, with a shared trainable prefix."""

import random
import time
from dataclasses import dataclass

import torch

from .lm import prompt_ids


@dataclass
class Target:
    inputs: list[int]
    start: int  # The last prompt token predicts the first answer token.
    indices: torch.Tensor
    log_probs: torch.Tensor


@torch.no_grad()
def teacher_target(model, tokenizer, item, top_k=20):
    """Cache only teacher top-k targets. Evidence never enters student input IDs."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    prompt = prompt_ids(tokenizer, item.question)
    teacher = prompt_ids(tokenizer, item.evidence + "\n\n" + item.question)
    answer = tokenizer.encode(item.answer, add_special_tokens=False)
    if not prompt or not answer or not teacher:
        raise ValueError("Empty prompt or answer")
    ids = torch.tensor([teacher + answer[:-1]], device=model.device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(answer)).logits[0]
    values, indices = logits.float().log_softmax(-1).topk(min(top_k, logits.size(-1)))
    return Target(prompt + answer[:-1], len(prompt) - 1, indices.cpu(), values.cpu())


def batches(pool, capacity, seed):
    """Pack intact items from a shuffled stream. Carry overflow into the next step."""
    if not pool or any(not 0 < len(t.inputs) <= capacity for t in pool):
        raise ValueError("Empty pool or a QA item exceeds the pack size")
    rng = random.Random(seed)
    order = list(pool)
    packed, used = [], 0
    while True:
        rng.shuffle(order)
        for target in order:
            length = len(target.inputs)
            if used + length > capacity:
                yield packed
                packed, used = [], 0
            packed.append(target)
            used += length


def masks(lengths, slots, window, device, dtype):
    """Shared prefix, block-causal QA, independent positions, native sliding visibility."""
    local = torch.cat([torch.arange(n, device=device) for n in lengths])
    col = torch.arange(len(local), device=device)
    starts = col - local
    within = (starts[:, None] == starts[None, :]) & (col[:, None] >= col[None, :])
    prefix = torch.ones((len(local), slots), dtype=torch.bool, device=device)

    def additive(left, right):
        visible = torch.cat((left, right), dim=1)
        mask = torch.zeros(visible.shape, dtype=dtype, device=device)
        return mask.masked_fill_(~visible, float("-inf"))[None, None]

    result = {"full_attention": additive(prefix, within)}
    if window:
        # Each QA starts immediately after the prefix in its own logical sequence.
        recent = local[:, None] + slots - torch.arange(slots, device=device) < window
        result["sliding_attention"] = additive(
            recent, within & (local[:, None] - local[None, :] < window)
        )
    return local, result


def student_logits(model, cartridge, packed):
    tokens, positions = [], []
    for item in packed:
        positions.extend(range(len(tokens) + item.start, len(tokens) + len(item.inputs)))
        tokens.extend(item.inputs)
    local, attention = masks(
        [len(x.inputs) for x in packed],
        cartridge.slots,
        getattr(model.config, "sliding_window", None),
        model.device,
        model.dtype,
    )
    return model(
        input_ids=torch.tensor([tokens], device=model.device),
        position_ids=(local + cartridge.next_position)[None],
        attention_mask=attention,
        past_key_values=cartridge.as_cache(model),
        use_cache=True,
        logits_to_keep=torch.tensor(positions, device=model.device),
    ).logits[0]


def forward_kl(logits, indices, log_probs):
    """KL of the truncated teacher against the full student, weighted by retained mass.

    Subtracting the detached log mass centers the loss without changing its
    student gradient relative to sparse teacher cross-entropy.
    """
    selected = logits.float().log_softmax(-1).gather(-1, indices)
    conditional = log_probs - log_probs.logsumexp(-1, keepdim=True)
    return (log_probs.exp() * (conditional - selected)).sum(-1)


def loss(model, cartridge, packed):
    logits = student_logits(model, cartridge, packed)
    ids = torch.cat([t.indices for t in packed]).to(model.device)
    lp = torch.cat([t.log_probs for t in packed]).to(model.device)
    return forward_kl(logits, ids, lp).sum() / len(packed)


def train(
    model,
    tokenizer,
    cartridge,
    pool,
    *,
    steps=4096,
    pack=2048,
    top_k=20,
    lr=0.02,
    seed=42,
    log=None,
    measure_every=0,
):
    """Update only Z. The caller can save or query the same cartridge afterwards."""
    if steps < 1 or lr <= 0:
        raise ValueError("Training requires positive steps and learning rate")
    model.eval().requires_grad_(False)
    targets = [teacher_target(model, tokenizer, item, top_k) for item in pool]
    stream = batches(targets, pack, seed)
    cartridge.to(model.device, torch.float32)
    optimizer = torch.optim.Adam(cartridge.parameters(), lr=lr, foreach=False)
    history = []
    if measure_every:
        # Use an independent iterator so measurements cannot advance the training stream.
        probe = next(batches(targets, pack, seed))

        @torch.no_grad()
        def measure(updates):
            value = loss(model, cartridge, probe).item()
            if log is not None:
                log({"updates": updates, "probe_kd": value})

        measure(0)
    for step in range(1, steps + 1):
        started = time.perf_counter()
        batch = next(stream)
        optimizer.zero_grad(set_to_none=True)
        cost = loss(model, cartridge, batch)
        if not torch.isfinite(cost):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        cost.backward()
        optimizer.step()
        history.append(cost.item())
        if log is not None:
            log(
                {
                    "step": step,
                    "update_seconds": time.perf_counter() - started,
                    "loss": history[-1],
                    "tokens": sum(len(t.inputs) for t in batch),
                    "answers": len(batch),
                    "supervised": sum(len(t.indices) for t in batch),
                }
            )
        if measure_every and (step % measure_every == 0 or step == steps):
            measure(step)
    optimizer.zero_grad(set_to_none=True)
    return history
