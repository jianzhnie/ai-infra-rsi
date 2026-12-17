"""Load imbalance and occupied time for offline records."""

import math

from autoresearch.common.stats import ratio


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
