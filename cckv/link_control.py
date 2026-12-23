"""Paired passage-selection control. No evaluation questions enter generation."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path

import torch

from . import lm, study
from .evaluate import write_lines

ARMS = ("ranked", "random")


def add_command(commands, common):
    p = commands.add_parser(
        "link-control",
        parents=[common],
        help="prepare paired ranked and length-matched random pools",
    )
    p.add_argument("document", type=Path)
    p.add_argument("--out", type=Path, required=True, help="new directory for both arms")
    p.add_argument("--dataset", choices=tuple(study.NEIGHBORS), required=True)
    p.add_argument("--neighbors", type=int, choices=(3, 4))
    p.add_argument("--draws", type=int, default=study.DRAWS)
    p.add_argument("--reranker", default=lm.RERANKER)
    p.add_argument("--rank-batch", type=int, default=8)
    p.add_argument(
        "--match-teacher",
        action="store_true",
        help="also require equal total teacher-forcing lengths after generation",
    )


def _matched_ids(tok, texts, anchor, ranked, tail, rng):
    """Sample without replacement, conditional on length and a different passage set."""
    fixed = {anchor}
    if tail is not None and tail in ranked:
        fixed.add(tail)
    choices = [i for i in range(len(texts)) if i not in fixed and i != tail]
    count = len(ranked) - len(fixed)
    if count < 1 or len(choices) <= count:
        return None

    def evidence(ids):
        return "\n\n".join(texts[i] for i in ids)

    reference = evidence(ranked)
    length = len(tok.encode(reference, add_special_tokens=False))
    # Re-tokenization can merge boundaries. Match the actual serialized evidence too.
    checked = {tuple(ranked)}
    for _ in range(64):
        ids = tuple(sorted([*fixed, *rng.sample(choices, count)]))
        if ids in checked:
            continue
        checked.add(ids)
        other = evidence(ids)
        if other != reference and len(tok.encode(other, add_special_tokens=False)) == length:
            return list(ids), length
    return None


def paired(tok, doc, rank, generate, *, neighbors, draws, seed, size=512, match_teacher=False):
    """Pair attempts and commit both items together so filtering cannot unbalance cells."""
    if min(neighbors, draws, size) < 1:
        raise ValueError("Need positive neighbors, attempts and passage size")
    texts = study.passages(tok, doc, size)
    n = len(tok.encode(doc, add_special_tokens=False))
    if len(texts) != (n + size - 1) // size:
        raise ValueError("Ambiguous tokenizer offsets for the paired passage boundaries")
    if len(texts) <= neighbors + 1:
        raise ValueError("Too few passages to change neighbors while retaining the anchor")
    tail = len(texts) - 1 if n % size else None
    anchors = random.Random(seed)
    cells = list(product(study.LEVELS, study.TYPES))
    schedule = random.Random(f"cells:{seed}")
    seen = {arm: set() for arm in ARMS}
    pools = {arm: [] for arm in ARMS}
    trace, groups = [], {}
    for attempt in range(draws):
        anchor = anchors.randrange(len(texts))
        if anchor not in groups:
            groups[anchor] = study.ranked_group(texts, anchor, rank, neighbors)
        ranked = groups[anchor]
        if attempt % len(cells) == 0:
            schedule.shuffle(cells)
        level, kind = cells[attempt % len(cells)]
        row = {
            "attempt": attempt,
            "anchor": anchor,
            "level": level,
            "kind": kind,
            "ranked": ranked,
            "item": None,
            "reason": None,
        }
        trace.append(row)
        rng = random.Random(f"neighbors:{seed}:{attempt}")
        alternative = _matched_ids(tok, texts, anchor, ranked, tail, rng)
        if alternative is None:
            row["reason"] = "no_length_match"
            continue
        row["random"], row["evidence_tokens"] = alternative
        row["source_tokens"] = sum(min(size, n - i * size) for i in ranked)
        row["generation_seed"] = rng.getrandbits(63)
        items, errors, lengths = {}, {}, {}
        for arm in ARMS:
            group = {str(i): texts[i] for i in row[arm]}
            item, reason = study.candidate(
                group,
                lambda prompt, seed=row["generation_seed"]: generate(prompt, seed),
                level,
                kind,
                seen[arm],
            )
            if reason:
                errors[arm] = reason
                continue
            items[arm] = item
            teacher, answer = lm.evidence_inputs(tok, item)
            if not answer:
                errors[arm] = "empty_answer_tokens"
            lengths[arm] = len(teacher) + len(answer) - 1
        row["teacher_tokens"] = lengths
        if errors:
            row.update(reason="verification", errors=errors)
            continue
        if match_teacher and lengths["ranked"] != lengths["random"]:
            row["reason"] = "teacher_length"
            continue
        row["item"] = len(pools["ranked"])
        for arm, item in items.items():
            item.control = {
                "arm": arm,
                "attempt": attempt,
                "anchor": anchor,
                "evidence_tokens": row["evidence_tokens"],
            }
            seen[arm].add(study.normalize(item.question))
            pools[arm].append(item)
    return pools, trace


def run(args, model, tok):
    if args.rank_batch < 1 or args.draws < 1:
        raise ValueError("Rank batch and draw count must be positive")
    if args.out.exists():
        raise ValueError("Use a fresh output directory for the paired study pools")
    doc = args.document.read_text(encoding="utf-8")
    neighbors = args.neighbors or study.NEIGHBORS[args.dataset]
    rank = lm.Reranker(args.reranker, args.device, args.rank_batch)

    def generate(prompt, seed):
        torch.manual_seed(seed)
        return lm.complete(model, tok, prompt)

    pools, trace = paired(
        tok,
        doc,
        rank,
        generate,
        neighbors=neighbors,
        draws=args.draws,
        seed=args.seed,
        match_teacher=args.match_teacher,
    )
    args.out.mkdir(parents=True)
    write_lines(args.out / "pairs.jsonl", trace)
    counts = {
        "protocol": "paired_selection",
        "seed": args.seed,
        "model": args.model,
        "dataset": args.dataset,
        "neighbors": neighbors,
        "reranker": args.reranker,
        "attempted": len(trace),
        "accepted": len(pools["ranked"]),
        "match_teacher": args.match_teacher,
        "passage_size": 512,
        "rejected": Counter(t["reason"] for t in trace if t["reason"]),
        "cells": Counter(f"{i.level}/{i.kind}" for i in pools["ranked"]),
        "pool_sha256": {},
    }
    for arm, items in pools.items():
        path = args.out / f"{arm}.jsonl"
        write_lines(path, (asdict(item) for item in items))
        counts["pool_sha256"][arm] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.out / "counts.json").write_text(json.dumps(counts) + "\n", encoding="utf-8")
    print(json.dumps(counts))
    if not counts["accepted"]:
        raise SystemExit("No accepted pair. Inspect pairs.jsonl before fitting.")
