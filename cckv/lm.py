"""Local inference adapters for the planner, generator, reranker and frozen LM."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, GenerationConfig

from .cache import Cartridge

QWEN = "Qwen/Qwen3-4B-Instruct-2507"
OLMO = "allenai/Olmo-3-7B-Instruct"
RERANKER = "Qwen/Qwen3-Reranker-0.6B"


def load(name, device):
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = (
        torch.bfloat16
        if device.startswith("cuda") and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    lm = AutoModelForCausalLM.from_pretrained(
        name, dtype=dtype, attn_implementation="sdpa", use_safetensors=True
    )
    return lm.eval().requires_grad_(False).to(device), tok


def prompt_ids(tokenizer, text, *, system=None):
    messages = [] if system is None else [{"role": "system", "content": system}]
    messages.append({"role": "user", "content": text})
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    prefix = "" if system is None else system + "\n\n"
    return tokenizer.encode(prefix + text + "\nAnswer:", add_special_tokens=False)


def evidence_inputs(tokenizer, item):
    """Shared tokenization for teacher forcing and paired length checks."""
    teacher = prompt_ids(tokenizer, item.evidence + "\n\n" + item.question)
    answer = tokenizer.encode(item.answer, add_special_tokens=False)
    return teacher, answer


def complete(model, tokenizer, text, limit=512, sample=True):
    text, _ = generate_turn(model, tokenizer, None, text, limit, sample)
    return text.strip()


@torch.no_grad()
def generate_turn(model, tokenizer, system, user, limit, sample):
    """Keep the assistant's exact continuation for subsequent teacher forcing."""
    ids = torch.tensor([prompt_ids(tokenizer, user, system=system)], device=model.device)
    sampling = (
        {"temperature": 0.6, "top_p": 1.0, "top_k": 0}
        if system is not None
        else {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    )
    config = GenerationConfig(
        max_new_tokens=limit,
        do_sample=sample,
        use_cache=True,
        **(sampling if sample else {}),
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    result = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        generation_config=config,
        use_model_defaults=False,
    )
    tokens = result[0, ids.shape[1] :].tolist()
    return tokenizer.decode(tokens, skip_special_tokens=True), tokens


class Reranker:
    """Score all candidate passages by the log odds of yes versus no."""

    def __init__(self, name, device, batch_size=8):
        self.model, self.tok = load(name, device)
        self.batch_size = batch_size
        self.labels = [self.tok.convert_tokens_to_ids(x) for x in ("no", "yes")]

    @torch.no_grad()
    def __call__(self, anchor, candidates):
        scores = []
        prefix = (
            "<|im_start|>system\nJudge whether the Document meets the requirements based "
            "on the Query and the Instruct provided. Note that the answer can only be "
            '"yes" or "no".<|im_end|>\n<|im_start|>user\n'
            "<Instruct>: Find a related passage with complementary information about "
            "the same entities, events or concepts as the query passage.\n"
            f"<Query>: {anchor}\n<Document>: "
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        for start in range(0, len(candidates), self.batch_size):
            prompts = [prefix + p + suffix for p in candidates[start : start + self.batch_size]]
            batch = self.tok(
                prompts,
                add_special_tokens=False,
                return_tensors="pt",
                padding=True,
                return_token_type_ids=False,
            ).to(self.model.device)
            logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits
            no, yes = logits[:, -1, self.labels].float().unbind(dim=-1)
            scores.extend((yes - no).tolist())
        return scores


@torch.no_grad()
def answer(model, tokenizer, cartridge, question, limit=128, *, cpu_offload=False):
    """Decode with ordinary causal attention. Do not extend the stored cartridge in place."""
    cache = cartridge.as_cache(model, cpu_offload=cpu_offload)
    ids = prompt_ids(tokenizer, question)
    pos = cartridge.next_position
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    output = []
    for _ in range(limit):
        y = model(
            input_ids=torch.tensor([ids], device=model.device),
            position_ids=torch.arange(pos, pos + len(ids), device=model.device)[None],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        token = int(y.logits[0, -1].argmax())
        if token in stops:
            break
        pos += len(ids)
        ids = [token]
        output.append(token)
    return tokenizer.decode(output, skip_special_tokens=True).strip()


def head_tail(ids, limit):
    """Whole KV uses the head and tail only if the document exceeds the available space."""
    if limit < 1:
        raise ValueError("The prompt leaves no space for document tokens")
    if len(ids) <= limit:
        return ids
    half = limit // 2
    return ids[: limit - half] + (ids[-half:] if half else [])


@torch.no_grad()
def whole_kv(model, ids):
    """Contiguous prefill with inter-block attention, distinct from independent AM chunks."""
    cache = DynamicCache()
    for start in range(0, len(ids), 4096):
        model.model(
            input_ids=torch.tensor([ids[start : start + 4096]], device=model.device),
            past_key_values=cache,
            use_cache=True,
        )
    return Cartridge(
        [(s.keys, s.values) for s in cache.layers], len(ids), model.config.model_type
    )
