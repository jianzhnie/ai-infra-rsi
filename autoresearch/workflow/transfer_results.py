"""Pair independent searches within each held-out task and repetition."""

from collections import Counter
from statistics import median

from autoresearch.common.stats import ratio, relative_delta


def _comparison(rows, reference, task):
    before, after = rows[reference], rows["treatment"]
    result = {
        "outcome": "unpaired",
        "relative_improvement": None,
        "first_confirmed_seconds_saved": None,
        "baseline_drift": None,
    }
    if before is None or after is None:
        return result
    if before["exclusions"] or after["exclusions"]:
        result["outcome"] = "excluded"
        return result
    # Compare the full range of measured baselines, not just the winning trials.
    if before["baseline_range"] and after["baseline_range"]:
        values = before["baseline_range"] + after["baseline_range"]
        high = max(values)
        drift = relative_delta(high, min(values), high) if high else 0.0
        result["baseline_drift"] = drift
        if task.max_baseline_drift is not None and drift > task.max_baseline_drift:
            result["outcome"] = "excluded"
            return result
    a, b = before["best_median"], after["best_median"]
    if a is None and b is None:
        result["outcome"] = "neither_confirmed"
    elif b is None:
        result["outcome"] = f"{reference}_only"
    elif a is None:
        result["outcome"] = "treatment_only"
    else:
        maximize = task.contract["objective"]["direction"] == "maximize"
        result.update(
            outcome="both_confirmed",
            relative_improvement=relative_delta(b, a, a)
            if maximize
            else relative_delta(a, b, a),
            first_confirmed_seconds_saved=before["first_confirmed_seconds"]
            - after["first_confirmed_seconds"],
        )
    return result


def _summarize(comparisons, reference):
    counts = Counter(row["outcome"] for row in comparisons)
    paired = len(comparisons) - counts["excluded"] - counts["unpaired"]
    delta = counts["treatment_only"] - counts[f"{reference}_only"]
    gains = [
        row["relative_improvement"]
        for row in comparisons
        if row["relative_improvement"] is not None
    ]
    times = [
        row["first_confirmed_seconds_saved"]
        for row in comparisons
        if row["first_confirmed_seconds_saved"] is not None
    ]
    return {
        "outcomes": dict(counts),
        "eligible_pairs": paired,
        "paired_success_rate_delta": ratio(delta, paired),
        "median_relative_improvement": median(gains) if gains else None,
        "median_first_confirmed_seconds_saved": median(times) if times else None,
    }


def pair_searches(tasks, repeats, arms, observations):
    """Keep the original A/B fields and compute the optional sweep independently."""
    pairs = []
    summaries = {}
    for task_id, task in tasks.items():
        objective = task.contract["objective"]
        comparisons = {name: [] for name in arms if name != "treatment"}
        for repeat in repeats:
            rows = {arm: observations.get((task_id, repeat, arm)) for arm in arms}
            for name, results in comparisons.items():
                results.append(_comparison(rows, name, task))
            pair = {
                "task_id": task_id,
                "repeat_id": repeat,
                "metric": objective["metric"],
                "unit": task.contract["unit"],
                "direction": objective["direction"],
                **rows,
                **comparisons["control"][-1],
            }
            if "sweep" in comparisons:
                pair["vs_sweep"] = comparisons["sweep"][-1]
            pairs.append(pair)
        summaries[task_id] = {
            name: _summarize(results, name) for name, results in comparisons.items()
        }
    return pairs, summaries
