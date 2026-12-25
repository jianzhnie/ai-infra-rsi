"""Interval overlap and paired regression checks."""

from autoresearch.common.stats import (
    occupied_duration,
    relative_delta,
    summarize_samples,
)
from autoresearch.common.validation import finite_number, finite_value

from .inputs import vector


def profile(ranks, unit):
    if not ranks or unit not in ("ns", "us", "ms"):
        raise ValueError("missing ranks or unit")
    result = {}
    for rank, row in ranks.items():
        c, m = row["compute"], row["comm"]
        if not isinstance(c, list) or not isinstance(m, list) or not c + m:
            raise ValueError("missing intervals")
        for start, stop in c + m:
            if finite_value(stop, "end") <= finite_value(start, "start"):
                raise ValueError("nonpositive interval")
        busy = occupied_duration(c + m)
        compute = occupied_duration(c)
        comm = occupied_duration(m)
        result[rank] = {
            "compute": compute,
            "comm": comm,
            "overlap": compute + comm - busy,
            "exposed": busy - compute,
        }
    return {"unit": unit, "ranks": result}


def typical(values):
    return summarize_samples(vector(values), "latency", allow_zero=False)["median"]


def regression(baseline, candidate, direction, max_regression_pct):
    before, after = typical(baseline), typical(candidate)
    if direction not in ("lower", "higher"):
        raise ValueError("direction must be lower or higher")
    left, right = (after, before) if direction == "lower" else (before, after)
    loss = relative_delta(left, right, before, percent=True)
    limit = finite_number(max_regression_pct, "limit", allow_zero=True)
    return {
        "status": "failed" if loss > limit else "passed",
        "baseline": before,
        "candidate": after,
        "regression_pct": loss,
    }
