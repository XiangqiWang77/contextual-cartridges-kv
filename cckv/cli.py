"""Command line entry points. Input and output paths are always supplied locally."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from . import lm, study
from .am import initialize
from .cache import Cartridge, compose
from .demo import demo
from .distill import train
from .evaluate import read_lines, score, write_lines


def build_parser():
    root = argparse.ArgumentParser(prog="cckv")
    commands = root.add_subparsers(dest="command", required=True)
    quick = commands.add_parser("demo", help="offline CPU round trip")
    quick.add_argument("--family", choices=["qwen3", "olmo3"], default="qwen3")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--model", default=lm.QWEN, help="checkpoint ID or local model directory"
    )
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--seed", type=int, default=42)
    syn = commands.add_parser("study", parents=[common], help="synthesize a reusable QA pool")
    syn.add_argument("document", type=Path)
    syn.add_argument("--out", type=Path, required=True)
    syn.add_argument("--pool", choices=("seb", "single"), default="seb")
    syn.add_argument("--reranker", default=lm.RERANKER)
    syn.add_argument("--neighbors", type=int, choices=(0, 3, 4), default=3)
    syn.add_argument("--passage-size", type=int, default=512)
    syn.add_argument("--rank-batch", type=int, default=8)
    syn.add_argument("--draws", type=int, help="number of single-chunk draws")
    syn.add_argument("--no-bloom", action="store_true")
    syn.add_argument("--no-filter", action="store_true")
    fit = commands.add_parser("fit", parents=[common], help="initialize, distill and export KV")
    fit.add_argument("document", type=Path)
    fit.add_argument("--study", type=Path)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--init", choices=["am", "first"], default="am")
    fit.add_argument("--rho", type=float, default=0.1)
    fit.add_argument("--chunk-size", type=int, default=4096)
    fit.add_argument("--steps", type=int, default=4096, help="0 exports the initial cache")
    fit.add_argument("--pack", type=int, default=2048)
    fit.add_argument("--top-k", type=int, default=20)
    fit.add_argument("--lr", type=float, default=0.02)
    audit = commands.add_parser("audit", parents=[common], help="post-hoc Bloom profile")
    audit.add_argument("pool", type=Path)
    for cmd in ["ask", "eval"]:
        p = commands.add_parser(cmd, parents=[common])
        p.add_argument("--cache", type=Path, nargs="+", required=True)
        p.add_argument("--max-new-tokens", type=int, default=128)
        if cmd == "ask":
            p.add_argument("--question", required=True)
        else:
            p.add_argument("--questions", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--metric", choices=["accuracy", "f1", "chrf"], required=True)
    return root


def synthesize(args, model, tok):
    doc = args.document.read_text(encoding="utf-8")
    single = args.pool == "single"
    if single:
        groups = study.isolated(study.passages(tok, doc, 2048), args.seed, args.draws)
    else:
        texts = study.passages(tok, doc, args.passage_size)
        rank = None
        if args.neighbors and len(texts) > 1:
            rank = lm.Reranker(args.reranker, args.device, args.rank_batch)
        groups = study.link(texts, rank, args.neighbors)
    # Keep generation reproducible even when loading the ranker consumes randomness.
    torch.manual_seed(args.seed)
    pool, counts = study.synthesize(
        groups,
        lambda prompt: lm.complete(model, tok, prompt),
        plan=not args.no_bloom,
        verify=not args.no_filter,
        single=single,
    )
    print(json.dumps(counts))
    if not pool:
        raise SystemExit(
            "No usable study items. Check the generator output or try another seed."
        )
    write_lines(args.out, map(asdict, pool))


def fit(args, model, tok):
    if args.steps < 0 or (args.steps and args.study is None):
        raise SystemExit("Provide --study with training, or set --steps 0")
    pool = [study.Study(**r) for r in read_lines(args.study)] if args.steps else []
    doc = args.document.read_text(encoding="utf-8")
    cache = initialize(model, tok, doc, args.rho, args.chunk_size, args.init)
    print(
        json.dumps(
            {"slots": cache.slots, "next_position": cache.next_position, "items": len(pool)}
        )
    )
    if args.steps:
        train(
            model,
            tok,
            cache,
            pool,
            steps=args.steps,
            pack=args.pack,
            top_k=args.top_k,
            lr=args.lr,
            seed=args.seed,
            log=lambda record: print(json.dumps(record), flush=True),
        )
    cache.save(args.out, dtype=model.dtype)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        print(json.dumps(demo(args.family)))
        return
    torch.manual_seed(args.seed)
    model, tok = lm.load(args.model, args.device)
    if args.command == "study":
        return synthesize(args, model, tok)
    if args.command == "fit":
        return fit(args, model, tok)
    if args.command == "audit":
        counts = Counter()
        for item in read_lines(args.pool):
            level = lm.complete(
                model, tok, study.AUDIT + item["question"], limit=12, sample=False
            )
            counts[level if level in study.LEVELS else "unclassified"] += 1
        print(json.dumps(counts))
        return
    cache = compose([Cartridge.load(path) for path in args.cache]).to(model.device)

    def predict(q):
        return lm.answer(model, tok, cache, q, args.max_new_tokens)

    if args.command == "ask":
        print(predict(args.question))
    else:
        rows = read_lines(args.questions)
        for row in rows:
            row["prediction"] = predict(row["question"])
        value = score(rows, args.metric)
        write_lines(args.out, rows)
        print(json.dumps({"questions": len(rows), args.metric: value}))
