"""Aggregate per-document predictions from scripts/sweep.sh."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean, stdev

from . import seeds
from .evaluate import read_lines, score

BUDGETS = ("0.05", "0.10", "0.15", "0.20")


def validate_scart(folder):
    """Verify that both initializations, at every budget, consumed the same new pool."""
    base = folder.parent.parent
    with (folder / "train.jsonl").open(encoding="utf-8") as f:
        header = json.loads(f.readline())
    counts = json.loads((base / "counts.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((base / "pool.jsonl").read_bytes()).hexdigest()
    if (
        header.get("pool_protocol") != seeds.PROTOCOL
        or counts.get("protocol") != seeds.PROTOCOL
        or counts.get("revision") != seeds.REVISION
        or header.get("pool_sha256") != digest
        or header["init"] != folder.name
        or header["seed"] != int(base.parent.name)
        or header["rho"] != float(folder.parent.name)
    ):
        raise ValueError("Missing or mismatched five-family SCart run. Regenerate and refit.")


def summarize(paths, metric, pool, init, draws=2000, seed=42):
    def load(trial, budget):
        rows = []
        for root in paths:
            folder = root / str(trial) / pool / budget / init
            if pool == "single":
                validate_scart(folder)
            rows.extend(read_lines(folder / "predictions.jsonl"))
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
        "protocol": seeds.PROTOCOL if pool == "single" else "linked_passages",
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
