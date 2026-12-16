"""Numeric validation, percentiles, and interval accounting for offline records."""

import math


def finite_number(value, label: str, *, allow_zero: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    if value < 0 or (value == 0 and not allow_zero):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{label} must be {qualifier}")
    return float(value)


def nonnegative_integer(value, label: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < 0 or (positive and value < 1):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{label} must be a {qualifier} integer")
    return value


def linear_percentile(values: list[float], percentile: float) -> float | None:
    return sorted_percentile(sorted(values), percentile)


def sorted_percentile(ordered: list[float], percentile: float) -> float | None:
    """Interpolate a quantile from ascending samples, including an empty series."""
    if not ordered:
        return None
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def merged_intervals(intervals: list[list[float]]) -> list[list[float]]:
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def occupied_duration(intervals: list[list[float]]) -> float:
    return sum(end - start for start, end in merged_intervals(intervals))
