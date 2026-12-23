"""Command line entry points. Input and output paths are always supplied locally."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from . import link_control, lm, resources, study, swap
from .am import initialize, layout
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
    swap.add_commands(commands, common)
    link_control.add_command(commands, common)
    resources.add_command(commands)
    syn = commands.add_parser("study", parents=[common], help="synthesize a reusable QA pool")
    syn.add_argument("document", type=Path)
    syn.add_argument("--out", type=Path, required=True)
    syn.add_argument("--pool", choices=("seb", "single", "scart"), default="seb")
    syn.add_argument(
        "--scart-seeds",
        choices=["five", "generic"],
        help="five original families (default) or Appendix A.2 generic ablation",
    )
    syn.add_argument(
        "--dataset",
        choices=tuple(study.DESCRIPTIONS),
        help="task profile for context descriptions and evidence-group size",
    )
    syn.add_argument("--patients", type=int, default=10, help="LongHealth corpus patient count")
    syn.add_argument("--reranker", default=lm.RERANKER)
    syn.add_argument(
        "--neighbors",
        type=int,
        choices=(0, 3, 4),
        help="related passages per anchor (LongHealth 4, otherwise 3, ablation 0)",
    )
    syn.add_argument("--passage-size", type=int, default=512)
    syn.add_argument("--rank-batch", type=int, default=8)
    syn.add_argument(
        "--draws",
        type=int,
        default=study.DRAWS,
        help="candidate attempts per document before filtering for either pool (default 250)",
    )
    syn.add_argument("--window-min", type=int, default=512, help="SCart minimum length")
    syn.add_argument("--window-max", type=int, default=4096, help="SCart maximum length")
    syn.add_argument("--trace", type=Path, help="separate audit log of token ranges per call")
    syn.add_argument("--rankings", type=Path, help="write scores for evidence-link evaluation")
    syn.add_argument("--no-bloom", action="store_true")
    syn.add_argument("--no-filter", action="store_true")
    fit = commands.add_parser("fit", parents=[common], help="initialize, distill and export KV")
    resources.position_args(fit)
    fit.add_argument("document", type=Path)
    fit.add_argument("--study", type=Path)
    fit.add_argument(
        "--expect-pool",
        choices=["scart", "generic", "seb", "paired-ranked", "paired-random"],
        help="reject legacy or mismatched synthesis protocols",
    )
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--init", choices=["am", "first"], default="am")
    budget = fit.add_mutually_exclusive_group()
    budget.add_argument("--rho", type=float, default=None)
    budget.add_argument("--slots", type=int, help="fixed First-k prefix size, e.g. 1024")
    fit.add_argument(
        "--no-reuse", action="store_true", help="require a single pass through study data"
    )
    fit.add_argument("--packs-per-step", type=int, default=1)
    fit.add_argument(
        "--truncate-answer",
        action="store_true",
        help="allow overlong assistant tails to be truncated",
    )
    fit.add_argument("--chunk-size", type=int, default=4096)
    fit.add_argument("--steps", type=int, default=4096, help="0 exports the initial cache")
    fit.add_argument("--pack", type=int, default=2048)
    fit.add_argument("--top-k", type=int, default=20)
    fit.add_argument("--lr", type=float, default=0.02)
    fit.add_argument(
        "--measure-every", type=int, default=0, help="extra fixed-batch KD interval"
    )
    audit = commands.add_parser("audit", parents=[common], help="post-hoc Bloom profile")
    audit.add_argument("pool", type=Path)
    audit.add_argument("--sample", type=int, help="sample questions without replacement")
    audit.add_argument("--reference", type=Path, help="test audit JSON for Bloom TV distance")
    for cmd in ["ask", "eval"]:
        p = commands.add_parser(cmd, parents=[common])
        resources.position_args(p)
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--cache", type=Path, nargs="+")
        source.add_argument("--whole", type=Path, help="Whole KV from a document")
        source.add_argument("--evidence-icl", type=Path, help="retrieve per question")
        p.add_argument("--reranker", default=lm.RERANKER)
        p.add_argument("--retrieve", type=int, default=4)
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
    single = args.pool in ("single", "scart")
    trace = [] if args.trace else None
    rankings = [] if args.rankings else None
    outputs = [p.resolve() for p in (args.out, args.trace, args.rankings) if p]
    if len(set(outputs)) != len(outputs) or args.document.resolve() in outputs:
        raise ValueError("Study pool, document and audits need distinct paths")
    if args.draws < 1 or args.passage_size < 1:
        raise ValueError("Draw count and passage size must be positive")
    profile = args.document.parent / "dataset.json"
    dataset = args.dataset or (
        json.loads(profile.read_text(encoding="utf-8"))["dataset"]
        if profile.exists()
        else "plain"
    )
    if dataset not in study.NEIGHBORS:
        raise ValueError("Unsupported dataset profile")
    neighbors = study.NEIGHBORS[dataset] if args.neighbors is None else args.neighbors
    if args.rankings and (single or not neighbors):
        raise ValueError("Saving rankings requires linked SEB passages")
    started = time.perf_counter()
    if single:
        if (
            args.no_bloom
            or args.no_filter
            or args.neighbors is not None
            or args.passage_size != 512
        ):
            raise ValueError("Evidence, Bloom and filter settings apply only to SEB")
        groups = study.isolated(
            tok,
            doc,
            args.seed,
            args.draws,
            low=args.window_min,
            high=args.window_max,
        )
    else:
        if args.scart_seeds:
            raise ValueError("SCart seed families require --pool scart")
        if (args.window_min, args.window_max) != (512, 4096):
            raise ValueError("Random window settings require --pool scart or single")
        rank = None
        if neighbors and len(tok.encode(doc, add_special_tokens=False)) > args.passage_size:
            rank = lm.Reranker(args.reranker, args.device, args.rank_batch)
        groups = study.linked_groups(
            tok,
            doc,
            args.passage_size,
            rank,
            neighbors,
            rankings,
            seed=args.seed,
            draws=args.draws,
        )
    # Keep generation reproducible even when loading the ranker consumes randomness.
    torch.manual_seed(args.seed)
    if single:
        pool, counts = study.synthesize_scart(
            groups,
            lambda *turn: lm.generate_turn(model, tok, *turn),
            seed=args.seed,
            mode=args.scart_seeds or "five",
            dataset=dataset,
            patients=args.patients,
            trace=trace,
        )
    else:
        pool, counts = study.synthesize(
            groups,
            lambda prompt: lm.complete(model, tok, prompt),
            plan=not args.no_bloom,
            verify=not args.no_filter,
            trace=trace,
        )
        counts.update(
            protocol="linked_passages",
            neighbors=neighbors,
            passage_size=args.passage_size,
            reranker=args.reranker if neighbors else None,
            bloom=not args.no_bloom,
            filter=not args.no_filter,
            sampling="uniform_anchor_with_replacement",
        )
    if counts["attempted"] != args.draws:
        raise RuntimeError("Unexpected synthesis attempt count")
    counts.update(
        seed=args.seed,
        dataset=dataset,
        model=args.model,
        draws=args.draws,
        accepted=len(pool),
        rejected=args.draws - len(pool),
        synthesis_seconds=time.perf_counter() - started,
    )
    if single:
        counts["length_bounds"] = [args.window_min, args.window_max]
    if trace is not None:
        write_lines(args.trace, trace)
    if rankings is not None:
        write_lines(args.rankings, rankings)
    if not pool:
        print(json.dumps(counts))
        raise SystemExit(
            "No usable study items. Check the generator output or try another seed."
        )
    write_lines(
        args.out,
        (
            {k: v for k, v in asdict(p).items() if k not in {"scart", "control"} or v}
            for p in pool
        ),
    )
    counts["pool_sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps(counts))


def fit(args, model, tok):
    if args.measure_every < 0:
        raise ValueError("Measurement interval cannot be negative")
    if args.steps < 0 or (args.steps and args.study is None):
        raise SystemExit("Provide --study with training, or set --steps 0")
    pool = [study.Study(**r) for r in read_lines(args.study)] if args.steps else []
    protocol = study.check_pool(pool, args.expect_pool)
    if args.rho is None and args.slots is None:
        args.rho = 0.1
    doc = args.document.read_text(encoding="utf-8")
    if args.pack < 1:
        raise ValueError("Pack size must be positive")
    ids = tok.encode(doc, add_special_tokens=False)
    rho = args.rho if args.rho is not None else 0.1
    blocks = layout(tok, ids, rho, args.chunk_size, args.init, args.slots)
    slots = sum(k for _, _, k in blocks)
    next_position = len(ids) if args.init == "am" else slots
    positions = resources.position_info(
        model.config, next_position, args.pack if args.steps else 0, args.positions
    )
    resources.check_positions(positions)
    state = resources.state_bytes(model.config, slots, args.cpu_offload, bool(args.steps))
    runtime = resources.runtime(model, args.cpu_offload)
    resources.check_memory(state, runtime)
    inputs = [
        doc,
        args.cpu_offload,
        args.positions,
        args.chunk_size,
        [asdict(p) for p in pool],
        args.rho,
        args.slots,
        args.no_reuse,
        args.packs_per_step,
        args.truncate_answer,
        args.seed,
        args.pack,
        args.steps,
        args.top_k,
        args.lr,
        args.model,
        args.measure_every,
    ]
    stream_id = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
        torch.cuda.synchronize(model.device)
    start = time.perf_counter()
    cache = initialize(
        model,
        tok,
        doc,
        rho,
        args.chunk_size,
        args.init,
        slots=args.slots,
        cpu_offload=args.cpu_offload,
    )
    if (cache.slots, cache.next_position) != (slots, next_position):
        raise RuntimeError("Initialization disagrees with preflight")
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    init_seconds = time.perf_counter() - start
    print(
        json.dumps(
            {
                "source_tokens": len(ids),
                "state_bytes": state,
                "positions": positions,
                "runtime": runtime,
                "slots": cache.slots,
                "next_position": cache.next_position,
                "items": len(pool),
                "steps": args.steps,
                "model": args.model,
                "teacher_top_k": args.top_k,
                "lr": args.lr,
                "chunk_size": args.chunk_size,
                "init": args.init,
                "pool_protocol": protocol,
                "pool_sha256": hashlib.sha256(args.study.read_bytes()).hexdigest()
                if pool
                else None,
                "rho": args.rho,
                "reuse": not args.no_reuse,
                "pack": args.pack,
                "packs_per_step": args.packs_per_step,
                "truncate_answer": args.truncate_answer,
                "seed": args.seed,
                "stream": stream_id,
                "init_seconds": init_seconds,
            }
        ),
        flush=True,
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
            measure_every=args.measure_every,
            packs_per_step=args.packs_per_step,
            reuse=not args.no_reuse,
            truncate_answer=args.truncate_answer,
            cpu_offload=args.cpu_offload,
            log=lambda record: print(json.dumps(record), flush=True),
        )
        if model.device.type == "cuda":
            print(
                json.dumps(
                    {
                        "peak_allocated_gb": torch.cuda.max_memory_allocated(model.device)
                        / 1e9,
                        "peak_reserved_gb": torch.cuda.max_memory_reserved(model.device) / 1e9,
                    }
                )
            )
    cache.save(args.out, dtype=model.dtype)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command in ("swap-prepare", "swap-rate"):
        return swap.offline(args)
    if args.command == "plan":
        return resources.plan(args)
    if args.command == "demo":
        print(json.dumps(demo(args.family)))
        return
    torch.manual_seed(args.seed)
    model, tok = lm.load(args.model, args.device)
    if args.command == "swap":
        return swap.run(args, model, tok)
    if args.command == "link-control":
        return link_control.run(args, model, tok)
    if args.command == "study":
        return synthesize(args, model, tok)
    if args.command == "fit":
        return fit(args, model, tok)
    if args.command == "audit":
        from .diagnostics import bloom_profile

        counts = Counter()
        rows = read_lines(args.pool)
        if args.sample is not None:
            if not 1 <= args.sample <= len(rows):
                raise ValueError("Requested audit sample exceeds available questions")
            rows = random.Random(args.seed).sample(rows, args.sample)
        for item in rows:
            level = lm.complete(
                model,
                tok,
                study.AUDIT + item.get("audit_question", item["question"]),
                limit=12,
                sample=False,
            )
            counts[level if level in study.LEVELS else "unclassified"] += 1
        reference = (
            json.loads(args.reference.read_text(encoding="utf-8"))["counts"]
            if args.reference
            else None
        )
        print(json.dumps({"counts": dict(counts), **bloom_profile(counts, reference)}))
        return
    rows = (
        [{"question": args.question}] if args.command == "ask" else read_lines(args.questions)
    )
    if not rows or args.max_new_tokens < 1:
        raise ValueError("Supply questions and a positive response budget")
    if args.cache:
        cache = compose([Cartridge.load(path) for path in args.cache])
        length = max(len(lm.prompt_ids(tok, r["question"])) for r in rows)
        info = resources.position_info(
            model.config, cache.next_position, length + args.max_new_tokens - 1, args.positions
        )
        resources.check_positions(info)
        if not args.cpu_offload:
            cache.to(model.device)
    else:
        if args.cpu_offload:
            raise ValueError("CPU prefix offload requires --cache")
        doc = (args.whole or args.evidence_icl).read_text(encoding="utf-8")
        limit = (
            model.config.max_position_embeddings
            - args.max_new_tokens
            - max(len(lm.prompt_ids(tok, r["question"])) for r in rows)
        )
        if args.whole:
            ids = tok.encode(doc, add_special_tokens=False)
            cache = lm.whole_kv(model, lm.head_tail(ids, limit))
        else:
            if args.retrieve < 1:
                raise ValueError("Select at least one passage")
            passages = study.passages(tok, doc)
            rank = lm.Reranker(args.reranker, args.device)

    def predict(q):
        if args.evidence_icl:
            scores = rank(q, passages)
            best = sorted(range(len(passages)), key=lambda i: -scores[i])[: args.retrieve]
            text = "\n\n".join(passages[i] for i in sorted(best))
            ids = tok.encode(text, add_special_tokens=False)
            prefix = lm.whole_kv(model, lm.head_tail(ids, limit))
        else:
            prefix = cache
        if args.cpu_offload:
            return lm.answer(model, tok, prefix, q, args.max_new_tokens, cpu_offload=True)
        return lm.answer(model, tok, prefix, q, args.max_new_tokens)

    if args.command == "ask":
        print(predict(args.question))
    else:
        for row in rows:
            row["prediction"] = predict(row["question"])
        value = score(rows, args.metric)
        write_lines(args.out, rows)
        print(json.dumps({"questions": len(rows), args.metric: value}))
