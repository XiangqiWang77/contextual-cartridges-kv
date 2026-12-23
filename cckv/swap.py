"""Section 3.1 and Appendix A.1. Build paired questions and score four logit gaps."""

import json
import math
import re
from collections import Counter
from pathlib import Path

import torch

from .cache import Cartridge
from .evaluate import read_lines, write_lines
from .lm import head_tail, prompt_ids, whole_kv


def make_pair(document, left, right, words=6, separator=None):
    """Exchange two chunks, preserving intervening whitespace and all unaffected text."""
    if words < 1 or separator == "":
        raise ValueError("Use positive cue length and a nonempty separator")
    pattern = re.escape(separator) if separator else r"\n[ \t]*\n(?:[ \t]*\n)*"
    pieces = re.split(f"({pattern})", document)
    positions = [i for i in range(0, len(pieces), 2) if pieces[i].strip()]
    chunks = [pieces[i] for i in positions]
    if not 0 <= left < right < len(chunks):
        raise ValueError(f"Require 0 <= left < right < {len(chunks)} (zero-based indices)")
    order = list(range(len(chunks)))
    order[left], order[right] = right, left
    for i, source in zip(positions, order):
        pieces[i] = chunks[source]
    probes = []
    new_pos = {source: i for i, source in enumerate(order)}
    for step, direction in [(1, "after"), (-1, "before")]:
        heads = [" ".join(s.split()[:words]) for s in chunks]
        tails = [" ".join(s.split()[-words:]) for s in chunks]
        cues, choices = (tails, heads) if step == 1 else (heads, tails)
        counts = Counter(cues)
        for i, cue in enumerate(cues):
            a, b = i + step, new_pos[i] + step
            if not (0 <= a < len(chunks) and 0 <= b < len(chunks)):
                continue
            old, new = choices[a], choices[order[b]]
            if counts[cue] != 1 or old == new:
                continue
            probes.append(
                {
                    "anchor": i,
                    "direction": direction,
                    "question": f'Which passage comes immediately {direction} "{cue}"?',
                    "old": old,
                    "new": new,
                }
            )
    if not probes:
        raise ValueError(
            "No unambiguous changed neighbors. Adjust chunks, indices or cue length."
        )
    return "".join(pieces), probes


def preference(gap_old_new, gap_new_old):
    """Preference for y, measured in the same orientation on BOTH documents."""
    return gap_old_new - gap_new_old


def paired_score(d_ab, d_ba, pi_ab, pi_ba):
    """Each input is logit(A) - logit(B). 'ab' puts the OLD neighbor first."""
    if not all(math.isfinite(v) for v in (d_ab, d_ba, pi_ab, pi_ba)):
        raise ValueError("All four gaps must be finite")
    original = preference(d_ab, d_ba)
    swapped = preference(pi_ab, pi_ba)
    shift = original - swapped
    return {
        "s_D": original,
        "s_pi": swapped,
        "d": shift,
        "score": 1.0 if shift > 0 else 0.5 if shift == 0 else 0.0,
    }


def summarize(rows):
    """Recompute from raw gaps, ignoring any stored derived fields."""
    if not rows:
        raise ValueError("At least one paired question is required")
    scores = Counter(paired_score(*(r[k] for k in GAP_KEYS))["score"] for r in rows)
    return {
        "questions": len(rows),
        "toward_new": scores[1],
        "ties": scores[0.5],
        "toward_old": scores[0],
        "swap_follow_pct": 100 * (scores[1] + 0.5 * scores[0.5]) / len(rows),
    }


GAP_KEYS = ("D_ab", "D_ba", "pi_ab", "pi_ba")


def presentations(probe):
    """A swap changes only the cache. Both option orders stay fixed across the pair."""
    if probe["old"] == probe["new"]:
        raise ValueError("Neighbors must be distinct")
    for a, b in (("old", "new"), ("new", "old")):
        yield f"{probe['question']}\nA. {probe[a]}\nB. {probe[b]}\nReply with A or B only."


def label_ids(tokenizer):
    labels = [tokenizer.encode(c, add_special_tokens=False) for c in ("A", "B")]
    if any(len(ids) != 1 for ids in labels) or labels[0] == labels[1]:
        raise ValueError("A and B must be distinct single-token labels")
    return [ids[0] for ids in labels]


@torch.no_grad()
def logit_gap(model, cache, ids, labels):
    """A fresh DynamicCache prevents any question or option from contaminating the next."""
    pos = cache.next_position
    out = model(
        input_ids=torch.tensor([ids], device=model.device),
        position_ids=torch.arange(pos, pos + len(ids), device=model.device)[None],
        past_key_values=cache.as_cache(model),
        use_cache=True,
        logits_to_keep=1,
    )
    a, b = out.logits[0, -1, labels].float().tolist()
    return a - b


def paired_rows(probes, original, swapped):
    rows = []
    for probe, before, after in zip(probes, original, swapped, strict=True):
        gaps = (*before, *after)
        rows.append({**probe, **dict(zip(GAP_KEYS, gaps, strict=True)), **paired_score(*gaps)})
    return rows


def add_commands(commands, common):
    prep = commands.add_parser("swap-prepare", help="make a paired order test from a document")
    prep.add_argument("document", type=Path)
    prep.add_argument("--left", type=int, required=True)
    prep.add_argument("--right", type=int, required=True)
    prep.add_argument("--words", type=int, default=6)
    prep.add_argument("--separator", help="literal separator (default blank lines)")
    prep.add_argument("--out", type=Path, required=True)
    calc = commands.add_parser("swap-rate", help="recompute Appendix A.2 from logit gaps")
    calc.add_argument("files", nargs="+", type=Path)
    test = commands.add_parser("swap", parents=[common], help="score two orders for each cache")
    test.add_argument("pair", type=Path)
    mode = test.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cache", type=Path, nargs=2, metavar=("ORIGINAL", "SWAPPED"))
    mode.add_argument("--whole", action="store_true", help="prefill each document in order")
    test.add_argument("--rho", type=float, default=0.15, help="prefix check for Figure 3")
    test.add_argument("--require-prefix", action="store_true")
    test.add_argument("--out", type=Path, required=True)


def offline(args):
    if args.command == "swap-rate":
        print(json.dumps(summarize([row for f in args.files for row in read_lines(f)])))
        return
    src = args.document.read_text(encoding="utf-8")
    dst, probes = make_pair(src, args.left, args.right, args.words, args.separator)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "original.txt").write_text(src, encoding="utf-8")
    (args.out / "swapped.txt").write_text(dst, encoding="utf-8")
    write_lines(args.out / "probes.jsonl", probes)
    print(json.dumps({"questions": len(probes), "chunks_swapped": [args.left, args.right]}))


def run(args, model, tok):
    if not 0 < args.rho <= 1:
        raise ValueError("Require 0 < rho <= 1")
    probes = read_lines(args.pair / "probes.jsonl")
    if not probes:
        raise ValueError("No paired questions")
    inputs = [[prompt_ids(tok, p) for p in presentations(probe)] for probe in probes]
    if any(a == b for a, b in inputs):
        raise ValueError("Both option orders tokenize identically for at least one probe")
    labels = label_ids(tok)
    docs = [
        tok.encode(
            (args.pair / f"{side}.txt").read_text(encoding="utf-8"), add_special_tokens=False
        )
        for side in ("original", "swapped")
    ]
    prefixes = [ids[: math.ceil(len(ids) * args.rho)] for ids in docs]
    same = prefixes[0] == prefixes[1]
    if args.require_prefix and not same:
        raise ValueError("First-k differs. Select chunks farther beyond the prefix.")
    limit = model.config.max_position_embeddings - max(len(p) for pair in inputs for p in pair)
    raw, slots = [], []
    for i, ids in enumerate(docs):
        cache = (
            whole_kv(model, head_tail(ids, limit))
            if args.whole
            else Cartridge.load(args.cache[i]).to(model.device, model.dtype)
        )
        slots.append(cache.slots)
        raw.append([[logit_gap(model, cache, ids, labels) for ids in pair] for pair in inputs])
        del cache
    rows = paired_rows(probes, *raw)
    write_lines(args.out, rows)
    print(
        json.dumps(
            {
                **summarize(rows),
                "same_first_k": same,
                "rho": args.rho,
                "source_tokens": list(map(len, docs)),
                "slots": slots,
            }
        )
    )
