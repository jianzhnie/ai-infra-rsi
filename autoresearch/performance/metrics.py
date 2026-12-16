"""Load imbalance and occupied time for offline records."""

import math

from autoresearch.stats import linear_percentile, ratio, sorted_percentile
from autoresearch.validation import finite_number, nonnegative_integer

__all__ = [
    "finite_number",
    "nonnegative_integer",
    "linear_percentile",
    "sorted_percentile",
    "merged_intervals",
    "occupied_duration",
    "load_distribution",
]


def load_distribution(values: list[int]) -> dict:
    """Population statistics for nonempty CP rank or MoE token counts."""
    total = sum(values)
    mean = total / len(values)
    maximum = max(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {
        "total": total,
        "mean": mean,
        "maximum": maximum,
        "max_over_mean": ratio(maximum, mean),
        "coefficient_of_variation": ratio(math.sqrt(variance), mean),
    }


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
