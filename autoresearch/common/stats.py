# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scalar statistics shared by offline records and profiler reports."""

import math
from typing import TypedDict

from .validation import finite_number, finite_value, require_list_size


def ratio(part: float, whole: float, *, zero: float | None = None) -> float | None:
    """Keep an undefined ratio distinct from a measured zero unless specified."""
    return part / whole if whole else zero


def pct(part: float, whole: float) -> float:
    """Profiler percentages use zero for empty measurement windows."""
    return part / whole * 100.0 if whole else 0.0


def linear_percentile(values: list[float], percentile: float) -> float | None:
    return sorted_percentile(sorted(values), percentile)


def sorted_percentile(ordered: list[float], percentile: float) -> float | None:
    """Interpolate a quantile from ascending samples, including an empty series."""
    percentile = finite_value(percentile, "percentile")
    if not 0 <= percentile <= 1:
        raise ValueError("percentile must be between 0 and 1")
    if not ordered:
        return None
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


class SampleStatistics(TypedDict):
    median: float
    min: float
    max: float
    count: int


def summarize_samples(
    samples: list, label: str, allow_zero: bool, *, minimum: int = 3
) -> SampleStatistics:
    """Summarize nonnegative measurements in their original units."""
    require_list_size(samples, f"{label} samples", minimum)
    for sample in samples:
        finite_number(sample, f"{label} sample", allow_zero=allow_zero)
    ordered = sorted(samples)
    count = len(ordered)
    middle = count // 2
    median = ordered[middle]
    if count % 2 == 0:
        left, right = ordered[middle - 1], median
        total = left + right
        # Adding two large floats can overflow even when their mean is finite.
        median = (
            left / 2 + right / 2
            if isinstance(total, float) and math.isinf(total)
            else total / 2
        )
    return {"median": median, "min": ordered[0], "max": ordered[-1], "count": count}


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
