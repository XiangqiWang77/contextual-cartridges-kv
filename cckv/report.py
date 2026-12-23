"""Aggregate per-document predictions from scripts/sweep.sh."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean, stdev

from . import seeds, study
from .evaluate import read_lines, score

BUDGETS = ("0.05", "0.10", "0.15", "0.20")


def _manifest(folder):
    base = folder.parent.parent
    with (folder / "train.jsonl").open(encoding="utf-8") as f:
        header = json.loads(f.readline())
    counts = json.loads((base / "counts.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((base / "pool.jsonl").read_bytes()).hexdigest()
    return header, counts, digest


def validate_scart(folder):
    """Verify that both initializations, at every budget, consumed the same new pool."""
    base = folder.parent.parent
    header, counts, digest = _manifest(folder)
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
    return header, counts, digest


def validate_sweep(folder):
    """Check the paper sweep before mixing runs from different pools and budgets."""
    base = folder.parent.parent
    header, counts, digest = (
        validate_scart(folder) if base.name == "single" else _manifest(folder)
    )
    seed = int(base.parent.name)
    pool = base / "pool.jsonl"
    with pool.open(encoding="utf-8") as f:
        kept = sum(bool(line.strip()) for line in f)
    if not (
        counts.get("draws") == counts.get("attempted") == study.DRAWS
        and counts.get("accepted") == header.get("items") == kept > 0
        and counts.get("rejected") == study.DRAWS - kept
        and counts.get("pool_sha256") == header.get("pool_sha256") == digest
        and counts.get("model") == header.get("model")
        and counts.get("seed") == header.get("seed") == seed
        and header.get("rho") == float(folder.parent.name)
        and header.get("init") == folder.name
        and header.get("steps") == 4096
        and header.get("pack") == 2048
        and header.get("packs_per_step") == 1
        and header.get("reuse")
        and not header.get("truncate_answer")
    ):
        raise ValueError(f"Expected the 250-draw, 4096-update paper sweep at {folder}")
    if base.name == "single":
        if counts.get("length_bounds") != [512, 4096]:
            raise ValueError("Expected uniform 512–4096 windows")
    elif not (
        base.name == "seb"
        and counts.get("protocol") == header.get("pool_protocol") == "linked_passages"
        and counts.get("sampling") == "uniform_anchor_with_replacement"
        and counts.get("neighbors") in (3, 4)
        and counts.get("passage_size") == 512
        and counts.get("bloom")
        and counts.get("filter")
    ):
        raise ValueError(f"Expected the full SEB protocol at {folder}")


def summarize(paths, metric, pool, init, draws=2000, seed=42):
    def load(trial, budget):
        rows = []
        for root in paths:
            folder = root / str(trial) / pool / budget / init
            validate_sweep(folder)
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
        "candidates_per_document": study.DRAWS,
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
