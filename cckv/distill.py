"""Bounded-teacher distillation on answer positions, with a shared trainable prefix."""

import random
import time
from contextlib import nullcontext
from dataclasses import dataclass

import torch
from transformers import DynamicCache

from .lm import evidence_inputs, prompt_ids
from .resources import visible_slots
from .study import scart_context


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
    if item.scart:
        # Replay B's exact input, including the system role. Never replay A's seed.
        system = scart_context(item.evidence, item.scart["dataset"], item.scart["patients"])
        teacher = prompt_ids(tokenizer, item.question, system=system)
        answer = item.scart["answer_ids"]
        if tokenizer.decode(answer, skip_special_tokens=True) != item.answer:
            raise ValueError("SCart token mismatch. Reuse the generator's tokenizer and pool.")
    else:
        teacher, answer = evidence_inputs(tokenizer, item)
    if not prompt or not answer or not teacher:
        raise ValueError("Empty prompt or answer")
    ids = torch.tensor([teacher + answer[:-1]], device=model.device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(answer)).logits[0]
    values, indices = logits.float().log_softmax(-1).topk(min(top_k, logits.size(-1)))
    return Target(prompt + answer[:-1], len(prompt) - 1, indices.cpu(), values.cpu())


def batches(pool, capacity, seed, *, reuse=True):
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
        if not reuse:
            if packed:
                yield packed
            return


class HostPrefix(DynamicCache):
    """Stateless training cache. Each packed call starts at the same physical prefix."""

    def __init__(self, model, cartridge):
        super().__init__()
        cartridge.validate(model)
        self.slots = cartridge.slots
        self.next_position = cartridge.next_position
        self.pairs = []
        for i, width in enumerate(visible_slots(model.config, self.slots)):
            # The other columns are always masked. Adam without weight decay leaves
            # them unchanged. These leaf views update the original FP32 storage.
            self.pairs.append(
                tuple(
                    torch.nn.Parameter(p.detach()[:, :, -width:, :])
                    for p in (cartridge.keys[i], cartridge.values[i])
                )
            )

    def parameters(self):
        return (p for pair in self.pairs for p in pair)

    def get_seq_length(self, layer_idx=0):
        return self.slots

    def get_mask_sizes(self, cache_position, layer_idx):
        return self.pairs[layer_idx][0].shape[2] + len(cache_position), 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # Never mutate the prefix or keep the staged layer on the accelerator.
        k, v = self.pairs[layer_idx]
        return (
            torch.cat((k.to(key_states), key_states), dim=2),
            torch.cat((v.to(value_states), value_states), dim=2),
        )


def masks(lengths, slots, window, device, dtype, *, trim_sliding=False):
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
        width = min(slots, window - 1) if trim_sliding else slots
        recent = local[:, None] + width - torch.arange(width, device=device) < window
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
        trim_sliding=isinstance(cartridge, HostPrefix),
    )
    return model(
        input_ids=torch.tensor([tokens], device=model.device),
        position_ids=(local + cartridge.next_position)[None],
        attention_mask=attention["full_attention"]
        if model.config.model_type == "llama"
        else attention,
        past_key_values=cartridge
        if isinstance(cartridge, HostPrefix)
        else cartridge.as_cache(model),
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
    packs_per_step=1,
    reuse=True,
    truncate_answer=False,
    cpu_offload=False,
):
    """Update only Z. The caller can save or query the same cartridge afterwards."""
    if steps < 1 or lr <= 0 or packs_per_step < 1:
        raise ValueError("Training requires positive steps and learning rate")
    model.eval().requires_grad_(False)
    targets = [teacher_target(model, tokenizer, item, top_k) for item in pool]
    if truncate_answer:
        for target in targets:
            if target.start >= pack:
                raise ValueError("A user message alone exceeds the pack size")
            if len(target.inputs) > pack:
                target.inputs = target.inputs[:pack]
                target.indices = target.indices[: pack - target.start]
                target.log_probs = target.log_probs[: pack - target.start]
    if not reuse:
        available = sum(1 for _ in batches(targets, pack, seed, reuse=False))
        if available < steps * packs_per_step:
            raise ValueError(
                f"Single pass has {available} packs, need {steps * packs_per_step}. "
                "Generate more conversations or lower the step count."
            )
    stream = batches(targets, pack, seed, reuse=reuse)
    cartridge.to("cpu" if cpu_offload else model.device, torch.float32)
    if cpu_offload:
        cartridge = HostPrefix(model, cartridge)
    optimizer = torch.optim.Adam(cartridge.parameters(), lr=lr, foreach=False)
    history = []
    if measure_every:
        # Use an independent iterator so measurements cannot advance the training stream.
        probe = next(batches(targets, pack, seed, reuse=reuse))

        @torch.no_grad()
        def measure(updates):
            value = loss(model, cartridge, probe).item()
            if log is not None:
                log({"updates": updates, "probe_kd": value})

        measure(0)
    for step in range(1, steps + 1):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        batch = []
        total = 0.0
        for _ in range(packs_per_step):
            packed = next(stream)
            # Moving Adam alone would leave every layer's K/V saved for backward.
            storage = torch.autograd.graph.save_on_cpu() if cpu_offload else nullcontext()
            with storage:
                cost = loss(model, cartridge, packed) / packs_per_step
            if not torch.isfinite(cost):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            cost.backward()
            total += cost.item()
            batch.extend(packed)
        optimizer.step()
        history.append(total)
        if log is not None:
            if model.device.type == "cuda":
                torch.cuda.synchronize(model.device)
            log(
                {
                    "step": step,
                    "packs": packs_per_step,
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
