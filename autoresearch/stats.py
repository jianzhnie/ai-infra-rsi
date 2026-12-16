# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scalar statistics shared by offline records and profiler reports."""

import math


def ratio(part: float, whole: float, *, zero: float | None = None) -> float | None:
    """Keep an undefined ratio distinct from a measured zero unless specified."""
    return part / whole if whole else zero


def pct(part: float, whole: float) -> float:
    """Profiler percentages use zero for empty measurement windows."""
    return 100.0 * part / whole if whole else 0.0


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
