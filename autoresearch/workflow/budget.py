"""Shared limits for scenario planning and experiment accounting."""

from autoresearch.common.validation import finite_number, nonnegative_integer


def validate_budget(budget: dict, *, allow_zero: bool) -> None:
    """Only ledger checks accept exhausted device or wall-time budgets."""
    if not isinstance(budget, dict) or set(budget) != {
        "max_experiments",
        "max_device_hours",
        "max_wall_seconds",
    }:
        raise ValueError("budget requires the three documented limits")
    nonnegative_integer(budget["max_experiments"], "max_experiments", positive=True)
    for field in ("max_device_hours", "max_wall_seconds"):
        finite_number(budget[field], field, allow_zero=allow_zero)
