"""Aggregate per-document predictions from scripts/sweep.sh."""

import argparse
import json
import random
from pathlib import Path
from statistics import mean, stdev

from .evaluate import read_lines, score

BUDGETS = ("0.05", "0.10", "0.15", "0.20")


def summarize(paths, metric, pool, init, draws=2000, seed=42):
    def load(trial, budget):
        rows = []
        for root in paths:
            rows.extend(
                read_lines(root / str(trial) / pool / budget / init / "predictions.jsonl")
            )
        return rows

    runs = [load(42, rho) for rho in BUDGETS]
    trials = [runs[1], load(43, "0.10"), load(44, "0.10")]
    for run in runs + trials:
        if len(run) != len(runs[0]) or any(
            any(a.get(k) != b.get(k) for k in ("question", "references", "options"))
            for a, b in zip(run, runs[0])
        ):
            raise ValueError("Question alignment differs across budgets or seeds")
    scores = [score(run, metric) for run in trials]
    overall = [score(run, metric) for run in runs]
    # Sample the same question indices across all four budgets in each replicate.
    rng = random.Random(seed)
    n = len(runs[0])
    replicates = []
    for _ in range(draws):
        indices = rng.choices(range(n), k=n)
        replicates.append(mean(score([run[i] for i in indices], metric) for run in runs))
    return {
        "pool": pool,
        "init": init,
        "metric": metric,
        "questions": n,
        "seeds_at_10pct": scores,
        "mean_at_10pct": mean(scores),
        "sd_at_10pct": stdev(scores),
        "by_budget": dict(zip(BUDGETS, overall)),
        "budget_mean": mean(overall),
        "bootstrap_se": stdev(replicates),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--metric", choices=["accuracy", "f1", "chrf"], required=True)
    p.add_argument("--draws", type=int, default=2000)
    args = p.parse_args()
    if args.draws < 2:
        p.error("Need at least two resamples")
    for pool in ("single", "seb"):
        for init in ("first", "am"):
            print(json.dumps(summarize(args.roots, args.metric, pool, init, args.draws)))


if __name__ == "__main__":
    main()
