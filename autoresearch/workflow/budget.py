"""Shared limits for scenario planning and experiment accounting."""

from decimal import Decimal

from autoresearch.common.validation import finite_number, nonnegative_integer


def validate_budget(budget: dict, *, allow_zero: bool) -> None:
    """Planning requires positive limits. Accounting and replay allow exhausted budgets."""
    if not isinstance(budget, dict) or set(budget) != {
        "max_experiments",
        "max_device_hours",
        "max_wall_seconds",
    }:
        raise ValueError("budget requires the three documented limits")
    nonnegative_integer(budget["max_experiments"], "max_experiments", positive=True)
    for field in ("max_device_hours", "max_wall_seconds"):
        finite_number(budget[field], field, allow_zero=allow_zero)


def ledger_usage(started: list[dict], budget: dict) -> tuple[float, float, list[str]]:
    """Charge recorded costs independently. Reaching a limit blocks another start."""
    validate_budget(budget, allow_zero=True)
    reasons = []
    if len(started) >= budget["max_experiments"]:
        reasons.append("experiment_limit_reached")
    totals = {}
    for field, reason in (
        ("device_hours", "device_budget_reached"),
        ("wall_seconds", "wall_budget_reached"),
    ):
        total = sum((Decimal(str(row[field])) for row in started), Decimal(0))
        if total >= Decimal(str(budget["max_" + field])):
            reasons.append(reason)
        totals[field] = finite_number(float(total), field, allow_zero=True)
    return totals["device_hours"], totals["wall_seconds"], reasons


def serial_budget_limit(seconds: Decimal, devices: int, budget: dict) -> str | None:
    """A fixed-device serial trial may finish exactly at either limit."""
    if seconds > Decimal(str(budget["max_wall_seconds"])):
        return "max_wall_seconds"
    if seconds * devices > Decimal(str(budget["max_device_hours"])) * 3600:
        return "max_device_hours"
    return None
