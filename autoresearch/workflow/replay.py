"""Compare two frozen orders over one ledger of serial, all-in trial costs."""

import argparse
from decimal import Decimal
from pathlib import Path

from autoresearch.common.json_io import print_json, read_json
from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    nonnegative_integer,
    unique_records,
)

from .budget import serial_budget_limit, trial_usage, validate_budget
from .kernel_cases import validate_cases
from .trials import evaluate_trials


def _prefix(order, cost, decisions, budget, devices):
    elapsed = Decimal(0)
    visited = []
    confirmed = []
    stopped = None
    for key in order:
        end = elapsed + cost[key]
        if len(visited) >= budget["max_experiments"]:
            stopped = "max_experiments"
        else:
            stopped = serial_budget_limit(end, devices, budget)
        if stopped:
            break
        visited.append(key)
        elapsed = end
        if decisions[key]["decision"] == "accepted":
            confirmed.append(key)
    _, usage = trial_usage(cost, decisions, devices, order=visited)
    hours = usage["device_hours"]
    return {
        "visited": visited,
        "confirmed": confirmed,
        **usage,
        "confirmed_per_device_hour": len(confirmed) / hours if hours else None,
        "stop_reason": stopped,
        "not_run": order[len(visited) :],
    }


def recommend(spec):
    """Rank only pre-run estimates. Outcomes are deliberately unavailable here."""
    exact_fields(spec, {"device_count", "budget", "forecast"}, "forecast input")
    devices = nonnegative_integer(spec["device_count"], "device_count", positive=True)
    budget = spec["budget"]
    validate_budget(budget, allow_zero=True)
    scores = {}
    fits = set()
    for row in unique_records(
        spec["forecast"], {"id", "seconds", "pass_probability"}, "forecast", "id"
    ):
        finite_number(row["seconds"], "estimated seconds")
        seconds = Decimal(str(row["seconds"]))
        probability = finite_number(
            row["pass_probability"], "pass_probability", allow_zero=True
        )
        if probability > 1:
            raise ValueError("pass_probability exceeds one")
        key = row["id"]
        scores[key] = Decimal(str(probability)) / seconds
        if serial_budget_limit(seconds, devices, budget) is None:
            fits.add(key)
    order = sorted(scores, key=lambda key: (key not in fits, -scores[key]))
    return {
        "order": order,
        "next_candidate": next((k for k in order if k in fits), None),
    }


def replay(spec):
    fields = {"device_count", "budget", "trials", "forecast"}
    cases = None
    if isinstance(spec, dict) and "kernel_cases" in spec:
        fields.add("kernel_cases")
        cases = validate_cases(spec["kernel_cases"])
    exact_fields(spec, fields, "replay")
    priority = recommend({k: spec[k] for k in ("device_count", "budget", "forecast")})[
        "order"
    ]
    devices = spec["device_count"]
    decisions, cost = evaluate_trials(
        spec["trials"], devices, set(), kernel_cases=cases
    )
    if sorted(priority) != sorted(cost):
        raise ValueError("Forecast must cover the same grid")
    return {
        "trials": decisions,
        "grid": _prefix(list(cost), cost, decisions, spec["budget"], devices),
        "priority": _prefix(priority, cost, decisions, spec["budget"], devices),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--forecast-only", action="store_true")
    args = parser.parse_args()
    try:
        handler = recommend if args.forecast_only else replay
        print_json(handler(read_json(args.ledger)))
    except (ValueError, OSError, OverflowError) as exc:
        parser.exit(1, f"Invalid replay: {exc}\n")


if __name__ == "__main__":
    main()
