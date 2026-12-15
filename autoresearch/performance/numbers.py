"""Numeric validation shared by offline performance tools."""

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
