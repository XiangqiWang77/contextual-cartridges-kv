"""Aggregate matched KD trajectories and the four study/initialization combinations."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from .evaluate import read_lines
from .report import BUDGETS, validate_scart
from .seeds import PROTOCOL

HORIZONS = (64, 128, 256, 512, 1024, 2048)
VARIANTS = {
    ("single", "first"): "cartridges",
    ("single", "am"): "am_only",
    ("seb", "first"): "seb_only",
    ("seb", "am"): "c_cart",
}


def convergence(first, am, horizons=HORIZONS, final=4096):
    """Compare a fixed evaluation batch after the same number of optimizer steps."""
    if (first[0]["init"], am[0]["init"]) != ("first", "am") or first[0]["stream"] != am[0][
        "stream"
    ]:
        raise ValueError("Need matched First-k and AM-Init runs")
    curves = [
        {r["updates"]: r["probe_kd"] for r in run if "probe_kd" in r} for run in (first, am)
    ]
    fk, matched = curves
    if fk.keys() != matched.keys() or not {0, final, *horizons} <= fk.keys():
        raise ValueError("Incomplete KD probes. Fit with --measure-every 1")
    result = {
        "step0_ratio": matched[0] / fk[0] if fk[0] else None,
        "first_final": fk[final],
        "am_final": matched[final],
    }
    for u in horizons:
        hit = min((t for t, v in matched.items() if v <= fk[u]), default=None)
        # Keep already-satisfied and never-reached thresholds explicit.
        result[f"hit_{u}"] = hit
        result[f"speedup_{u}"] = u / hit if hit else None
    for key, log in (("first", first), ("am", am)):
        seconds = [r["update_seconds"] for r in log if "update_seconds" in r]
        if seconds:
            result[f"{key}_sec_per_update"] = median(seconds)
            if key == "am":
                result["fit_updates"] = log[0]["init_seconds"] / median(seconds)
        if "peak_allocated_gb" in log[-1]:
            result[f"{key}_peak_gb"] = log[-1]["peak_allocated_gb"]
    return result


def matched_report(roots, pool):
    pairs = []
    for root in roots:
        for budget in BUDGETS:
            folder = root / "42" / pool / budget
            if pool == "single":
                for method in ("first", "am"):
                    validate_scart(folder / method)
            pairs.append(
                convergence(*(read_lines(folder / m / "train.jsonl") for m in ("first", "am")))
            )
    keys = sorted(set().union(*(row.keys() for row in pairs)))
    values = {k: [r[k] for r in pairs if r.get(k) is not None] for k in keys}
    return {
        "pool": pool,
        "pairs": len(pairs),
        "medians": {k: median(v) if v else None for k, v in values.items()},
        "valid_counts": {k: len(v) for k, v in values.items()},
        "per_pair": pairs,
    }


def across_settings(reports):
    """Figure 7 and Table 3. One file per model/task. Average equally within each seed."""
    from scipy.stats import ttest_ind

    cells = []
    for rows in reports:
        if any(r["pool"] == "single" and r.get("protocol") != PROTOCOL for r in rows):
            raise ValueError("Legacy or generic baseline in input reports")
        if len(rows) != 4 or len({(r["metric"], r["questions"]) for r in rows}) != 1:
            raise ValueError("Each report needs four variants on one model/task")
        by_method = {VARIANTS[r["pool"], r["init"]]: r for r in rows}
        if len(by_method) != 4 or any(len(r["seeds_at_10pct"]) != 3 for r in rows):
            raise ValueError("Check variants and seed counts")
        cells.append(by_method)
    if not cells:
        raise ValueError("Supply at least one model/task report")
    by_budget = {}
    for rho in BUDGETS:
        table = [{k: r["by_budget"][rho] for k, r in cell.items()} for cell in cells]
        best = mean(max(r["am_only"], r["seb_only"]) for r in table)
        scores = {name: mean(r[name] for r in table) for name in VARIANTS.values()}
        by_budget[rho] = {**scores, "best_single": best, "lead": scores["c_cart"] - best}
    seeds = {
        k: [mean(c[k]["seeds_at_10pct"][s] for c in cells) for s in range(3)]
        for k in VARIANTS.values()
    }
    tests = {}
    for method in ("cartridges", "am_only", "seb_only"):
        a, b = seeds["c_cart"], seeds[method]
        tests[method] = (
            None
            if len(set(a)) == len(set(b)) == 1
            else float(ttest_ind(a, b, equal_var=False, alternative="two-sided").pvalue)
        )
    return {
        "settings": len(cells),
        "metrics": dict(Counter(c["c_cart"]["metric"] for c in cells)),
        "by_budget": by_budget,
        "macro_scores_by_seed": seeds,
        "welch_p": tests,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["convergence", "settings"])
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--pool", choices=["seb", "single"], default="seb")
    args = parser.parse_args()
    if args.command == "settings":
        report = across_settings([read_lines(p) for p in args.inputs])
    else:
        report = matched_report(args.inputs, args.pool)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
