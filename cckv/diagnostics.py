"""Post-hoc diagnostics for Appendices A.2, C and E. Never called by fit or study."""

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean, median

from .evaluate import read_lines, score, write_lines
from .study import DRAWS, LEVELS, normalize

SIZE = 512


def annotate(document, offsets, row):
    """Map half-open character spans or unique verbatim paragraphs to passage IDs."""
    spans = list(row.get("gold_spans", []))
    for paragraph in row.get("gold_paragraphs", []):
        if not paragraph or document.count(paragraph) != 1:
            raise ValueError("Missing or ambiguous paragraph. Supply gold_spans instead.")
        i = document.index(paragraph)
        spans.append([i, i + len(paragraph)])
    gold = set(row.get("gold_passages", []))
    for a, b in spans:
        if not 0 <= a < b <= len(document):
            raise ValueError("Gold span outside the document")
        hit = {i // SIZE for i, (x, y) in enumerate(offsets) if y > a and x < b and x < y}
        if not hit:
            raise ValueError("Gold span covers no tokens")
        gold.update(hit)
    if not gold or not all(isinstance(p, int) and 0 <= p * SIZE < len(offsets) for p in gold):
        raise ValueError("Missing or invalid gold passages")
    return dict(row, gold_passages=sorted(gold), n_tokens=len(offsets))


def visible(call, n):
    """Count a passage only if the teacher got the entire passage in this call."""
    ids = set()
    for a, b in call["ranges"]:
        if not 0 <= a < b <= n:
            raise ValueError("Call range outside document")
        for i in range(a // SIZE, (b - 1) // SIZE + 1):
            if a <= i * SIZE and min((i + 1) * SIZE, n) <= b:
                ids.add(i)
    return ids


def groups(rows, calls):
    if not rows or not calls:
        raise ValueError("Need questions and synthesis call traces")
    n = rows[0]["n_tokens"]
    for r in rows:
        gold = set(r["gold_passages"])
        if r["n_tokens"] != n or not gold or min(gold) < 0 or max(gold) * SIZE >= n:
            raise ValueError("Use mapped questions for a single document")
    return [visible(c, n) for c in calls]


def split_report(rows, calls, rho, metric=None):
    """All attempted calls count for co-visibility, including rejected study items."""
    if not 0 < rho <= 1:
        raise ValueError("Invalid prefix budget")
    views = groups(rows, calls)
    union = set().union(*views)
    prefix = math.ceil(rho * rows[0]["n_tokens"])
    parts = defaultdict(list)
    fractions = []
    for row in rows:
        gold = set(row["gold_passages"])
        parts["outside" if min(gold) * SIZE >= prefix else "overlaps_prefix"].append(row)
        parts["single" if len(gold) == 1 else "multiple"].append(row)
        parts["seen" if any(gold <= v for v in views) else "never"].append(row)
        fractions.append(len(gold & union) / len(gold))
    return {
        "questions": len(rows),
        "prefix_tokens": prefix,
        "outside_pct": 100 * len(parts.get("outside", [])) / len(rows),
        "view": mean(fractions),
        "median_tokens_per_call": median(sum(b - a for a, b in c["ranges"]) for c in calls),
        "splits": {
            k: {"n": len(v), **({metric: score(v, metric)} if metric else {})}
            for k, v in parts.items()
        },
    }


def paired_splits(ranked, control, metric):
    """Split both predictions by the same gold annotations, never by generated citations."""
    if not ranked or len(ranked) != len(control):
        raise ValueError("Need equally sized prediction files")
    parts = defaultdict(list)
    for a, b in zip(ranked, control, strict=True):
        for field in ("question", "references", "options", "gold_passages", "n_tokens"):
            if a.get(field) != b.get(field):
                raise ValueError("Question alignment or gold passages differ")
        ids = set(a.get("gold_passages", []))
        if not ids or any(not isinstance(i, int) or i < 0 for i in ids):
            raise ValueError("Map gold passages before evaluating both arms")
        parts["single" if len(ids) == 1 else "multiple"].append((a, b))
    result = {}
    for name, pairs in parts.items():
        left, right = zip(*pairs)
        x, y = score(left, metric), score(right, metric)
        result[name] = {"n": len(pairs), "ranked": x, "random": y, "delta": x - y}
    return {"metric": metric, "splits": result}


def tfidf_top_five(query, candidates):
    """Rank by question text only. Use smoothed IDF fit to this draw, with stable ties."""

    def terms(text):
        return Counter(re.findall(r"\w+", text.casefold()))

    docs = [terms(item["question"]) for item in candidates]
    df = Counter(term for doc in docs for term in doc)
    idf = {t: 1 + math.log((1 + len(docs)) / (1 + n)) for t, n in df.items()}

    def vector(counts):
        vec = {t: count * idf[t] for t, count in counts.items() if t in idf}
        norm = math.sqrt(sum(x * x for x in vec.values())) or 1
        return {t: x / norm for t, x in vec.items()}

    q = vector(terms(query))

    def similarity(i):
        return sum(q.get(t, 0) * val for t, val in vector(docs[i]).items())

    return [candidates[i] for i in sorted(range(len(docs)), key=similarity, reverse=True)[:5]]


def utility(rows, pool, metric, seed=42, sample=None):
    """Table 7. Average five answer scores, using the retained pool by default."""
    if sample is None:
        sample = min(len(pool), DRAWS)
    if not rows or not 5 <= sample <= len(pool):
        raise ValueError("Need questions and at least the requested audit sample (minimum 5)")
    subset = random.Random(seed).sample(pool, sample)
    per_question = []
    for row in rows:
        query = row.get("audit_question", row["question"])
        nearest = tfidf_top_five(query, subset)
        per_question.append(mean(answer_score(row, p, metric) for p in nearest))
    return {"sample": sample, "top5_utility": mean(per_question), "per_question": per_question}


def answer_match(rows, pool, seed=42, sample=DRAWS, draws=5):
    """Appendix C, Table 3. Best of five in sentence chrF units for each independent draw."""
    if not rows or draws < 1 or not 5 <= sample <= len(pool):
        raise ValueError("Need test rows, positive draws and enough study items per draw")
    rng = random.Random(seed)
    values = []
    for row in rows:
        query = row.get("audit_question", row["question"])
        best = []
        for _ in range(draws):
            nearest = tfidf_top_five(query, rng.sample(pool, sample))
            best.append(max(answer_score(row, p, "chrf") for p in nearest) * 100)
        values.append(mean(best))
    return {"sample": sample, "draws": draws, "mean_chrf": mean(values), "per_question": values}


def answer_score(row, item, metric):
    # Sentence chrF here. Main MTOB evaluation uses corpus chrF.
    return score([dict(row, prediction=item["answer"])], metric) / 100


def coverage(rows, pool, calls, lengths, metric, seed=42, budget=40000, draws=5):
    """Figure 15. Sample complete items without replacement within each draw."""
    views = groups(rows, calls)
    indexed = [(c["item"], v) for c, v in zip(calls, views) if c["item"] is not None]
    if [i for i, _ in indexed] != list(range(len(pool))):
        raise ValueError("Pool and accepted call indices do not agree")
    if (
        not pool
        or len(lengths) != len(pool)
        or min(lengths) < 1
        or draws < 1
        or not max(lengths) <= budget <= sum(lengths)
    ):
        raise ValueError("Supply a larger study pool or change the token budget")
    rng = random.Random(seed)
    hits = [[answer_score(r, p, metric) for p in pool] for r in rows]
    used, per_row = [], [[] for _ in rows]
    for _ in range(draws):
        order = rng.sample(range(len(pool)), len(pool))
        kept, tokens = [], 0
        for i in order:
            if tokens + lengths[i] <= budget:
                kept.append(i)
                tokens += lengths[i]
        used.append(tokens)
        union = set().union(*(indexed[i][1] for i in kept))
        for j, r in enumerate(rows):
            gold = set(r["gold_passages"])
            per_row[j].append((len(gold & union) / len(gold), max(hits[j][i] for i in kept)))
    measures = [
        {
            "chunks": len(set(r["gold_passages"])),
            "view": mean(x for x, _ in pairs),
            "gold": mean(y for _, y in pairs),
        }
        for r, pairs in zip(rows, per_row)
    ]
    result = {"tokens_used": used, "per_question": measures}
    for label, single in [("single", True), ("multiple", False)]:
        subset = [m for m in measures if (m["chunks"] == 1) == single]
        if subset:
            result[label] = {k: mean(m[k] for m in subset) for k in ("view", "gold")}
    return result


def auc(pairs):
    """Tie-aware rank statistic on (score, is_link) rows."""
    lower, wins, positives = 0, 0, 0
    for _, block in groupby(sorted(pairs), key=lambda x: x[0]):
        labels = [x[1] for x in block]
        pos = sum(labels)
        neg = len(labels) - pos
        wins += pos * (lower + neg / 2)
        lower += neg
        positives += pos
    return wins / (positives * lower) if positives and lower else None


def retrieval(rows, rankings):
    """Appendix E.3. Rank all non-anchor passages with binary relevance per question."""
    if not rows:
        raise ValueError("Need mapped questions")
    n = math.ceil(rows[0]["n_tokens"] / SIZE)
    by_anchor = {r["anchor"]: {int(i): v for i, v in r["scores"].items()} for r in rankings}
    if len(by_anchor) != len(rankings):
        raise ValueError("Expected one score vector per anchor")
    ndcg, recall, linked = [], [], defaultdict(set)
    for row in rows:
        gold = set(row["gold_passages"])
        if row["n_tokens"] != rows[0]["n_tokens"] or not gold <= set(range(n)):
            raise ValueError("Use mapped questions for one document")
        if len(gold) < 2:
            continue
        for anchor in sorted(gold):
            relevant = gold - {anchor}
            linked[anchor].update(relevant)
            scores = by_anchor.get(anchor, {})
            if set(scores) != set(range(n)) - {anchor} or not all(
                map(math.isfinite, scores.values())
            ):
                raise ValueError("Need one finite score per non-anchor passage")
            ids = sorted(scores, key=lambda i: (-scores[i], i))
            dcg = sum(1 / math.log2(j + 2) for j, i in enumerate(ids[:10]) if i in relevant)
            ideal = sum(1 / math.log2(j + 2) for j in range(min(10, len(relevant))))
            ndcg.append(dcg / ideal)
            recall.append(len(set(ids[:5]) & relevant) / len(relevant))
    if not ndcg:
        raise ValueError("No multi-passage questions")
    pairs = [(s, j in gold) for i, gold in linked.items() for j, s in by_anchor[i].items()]
    return {
        "anchor_questions": len(ndcg),
        "ndcg_at_10": mean(ndcg),
        "recall_at_5": mean(recall),
        "link_auroc": auc(pairs),
    }


def bloom_profile(counts, reference=None):
    def pct(values):
        total = sum(values.get(k, 0) for k in LEVELS)
        if total <= 0:
            raise ValueError("No classified questions")
        return {k: 100 * values.get(k, 0) / total for k in LEVELS}

    shares = pct(counts)
    result = {"percent": shares}
    if reference is not None:
        test = pct(reference)
        result["tv_pp"] = sum(abs(shares[k] - test[k]) for k in LEVELS) / 2
    return result


def run(args):
    rows = read_lines(args.rows)
    if args.task == "paired-splits":
        return paired_splits(rows, read_lines(args.control), args.metric)
    if args.task == "links":
        return retrieval(rows, read_lines(args.rankings))
    if args.task == "splits":
        return split_report(rows, read_lines(args.trace), args.rho, args.metric)
    if args.task == "utility":
        return utility(rows, read_lines(args.pool), args.metric, args.seed, args.sample)
    if args.task == "answer-match":
        return answer_match(rows, read_lines(args.pool), args.seed, args.sample, args.draws)
    if args.task == "profile":
        if not rows:
            raise ValueError("Empty pool")
        counts = Counter(normalize(r["question"]) for r in rows)
        return {"items": len(rows), "distinct_pct": 100 * len(counts) / len(rows)}
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if args.task == "coverage":
        pool = read_lines(args.pool)
        text = [
            p["question"] + "\n" + p["answer"] if args.count == "qa" else p["evidence"]
            for p in pool
        ]
        lengths = [len(tok.encode(s, add_special_tokens=False)) for s in text]
        return coverage(
            rows,
            pool,
            read_lines(args.trace),
            lengths,
            args.metric,
            args.seed,
            args.budget,
            args.draws,
        )
    doc = args.document.read_text(encoding="utf-8")
    offsets = tok(doc, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    mapped = [annotate(doc, offsets, r) for r in rows]
    write_lines(args.out, mapped)
    return {"questions": len(rows), "n_tokens": len(offsets)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    for name in ("map", "splits", "links", "utility", "coverage", "profile", "answer-match"):
        p = sub.add_parser(name)
        p.add_argument("rows", type=Path)
        if name == "map":
            p.add_argument("--document", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
        if name in {"map", "coverage"}:
            p.add_argument("--tokenizer", required=True)
        if name in {"coverage", "splits"}:
            p.add_argument("--trace", type=Path, required=True)
        if name in {"coverage", "utility", "splits"}:
            p.add_argument(
                "--metric", choices=["accuracy", "f1", "chrf"], required=name != "splits"
            )
        if name in {"coverage", "utility", "answer-match"}:
            p.add_argument("--pool", type=Path, required=True)
            p.add_argument("--seed", type=int, default=42)
        if name == "coverage":
            p.add_argument("--budget", type=int, default=40000)
            p.add_argument("--draws", type=int, default=5)
            p.add_argument("--count", choices=["qa", "evidence"], default="qa")
        if name == "splits":
            p.add_argument("--rho", type=float, default=0.1)
        if name == "utility":
            p.add_argument("--sample", type=int, help="default up to 250 accepted items")
        if name == "answer-match":
            p.add_argument("--sample", type=int, default=DRAWS)
            p.add_argument("--draws", type=int, default=5)
        if name == "links":
            p.add_argument("--rankings", type=Path, required=True)
    paired = sub.add_parser("paired-splits", help="compare predictions by gold passage count")
    paired.add_argument("rows", type=Path, help="ranked predictions")
    paired.add_argument("--control", type=Path, required=True, help="random predictions")
    paired.add_argument("--metric", choices=["accuracy", "f1", "chrf"], required=True)
    print(json.dumps(run(parser.parse_args()), allow_nan=False))


if __name__ == "__main__":
    main()
