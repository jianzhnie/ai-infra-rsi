"""Shared limits for scenario planning and experiment accounting."""

from dataclasses import dataclass, field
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
    for key in ("max_device_hours", "max_wall_seconds"):
        finite_number(budget[key], key, allow_zero=allow_zero)


@dataclass
class Cost:
    """Convert to floating point only after adding all charges, including failures."""

    count: int = 0
    wall_seconds: Decimal = Decimal(0)
    device_seconds: Decimal = Decimal(0)

    def include(self, other: "Cost") -> None:
        self.count += other.count
        self.wall_seconds += other.wall_seconds
        self.device_seconds += other.device_seconds

    def report(self) -> dict:
        return {
            "count": self.count,
            "wall_seconds": finite_number(
                float(self.wall_seconds), "wall_seconds", allow_zero=True
            ),
            "device_hours": finite_number(
                float(self.device_seconds / 3600), "device_hours", allow_zero=True
            ),
        }


@dataclass
class CostLedger:
    total: Cost = field(default_factory=Cost)
    groups: dict[str, Cost] = field(default_factory=dict)

    def add(self, label: str, cost: Cost) -> None:
        self.total.include(cost)
        self.groups.setdefault(label, Cost()).include(cost)

    def breakdown(self) -> dict:
        return {key: cost.report() for key, cost in self.groups.items()}


def ledger_usage(started: list[dict], budget: dict) -> tuple[CostLedger, list[str]]:
    """Charge recorded costs independently. Reaching a limit blocks another start."""
    validate_budget(budget, allow_zero=True)
    ledger = CostLedger()
    for row in started:
        ledger.add(
            row["status"],
            Cost(
                1,
                Decimal(str(row["wall_seconds"])),
                Decimal(str(row["device_hours"])) * 3600,
            ),
        )
    reasons = []
    if ledger.total.count >= budget["max_experiments"]:
        reasons.append("experiment_limit_reached")
    if ledger.total.device_seconds >= Decimal(str(budget["max_device_hours"])) * 3600:
        reasons.append("device_budget_reached")
    if ledger.total.wall_seconds >= Decimal(str(budget["max_wall_seconds"])):
        reasons.append("wall_budget_reached")
    return ledger, reasons


def trial_usage(
    costs, decisions, devices: int, *, order=None
) -> tuple[CostLedger, dict]:
    """Account for the visited prefix only, in the actual order of evaluation."""
    ledger = CostLedger()
    first = None
    for key in costs if order is None else order:
        seconds = costs[key]
        outcome = decisions[key]["decision"]
        ledger.add(outcome, Cost(1, seconds, seconds * devices))
        if outcome == "accepted" and first is None:
            first = ledger.total.report()
    total = ledger.total.report()
    return ledger, {
        "wall_seconds": total["wall_seconds"],
        "device_hours": total["device_hours"],
        "first_confirmed_seconds": first["wall_seconds"] if first else None,
        "first_confirmed_device_hours": first["device_hours"] if first else None,
        "cost_by_outcome": ledger.breakdown(),
    }


def serial_budget_limits(seconds: Decimal, devices: int, budget: dict) -> list[str]:
    """A fixed-device serial trial may finish exactly at either limit."""
    exceeded = []
    if seconds > Decimal(str(budget["max_wall_seconds"])):
        exceeded.append("max_wall_seconds")
    if seconds * devices > Decimal(str(budget["max_device_hours"])) * 3600:
        exceeded.append("max_device_hours")
    return exceeded


def serial_budget_limit(seconds: Decimal, devices: int, budget: dict) -> str | None:
    """Replay stops at the first limit; auditing uses all simultaneous overruns."""
    limits = serial_budget_limits(seconds, devices, budget)
    return limits[0] if limits else None
