"""Compare two frozen orders over one ledger of serial, all-in trial costs."""

import argparse
from decimal import Decimal
from pathlib import Path

from autoresearch.common.decisions import comparison_decision
from autoresearch.common.json_io import print_json, read_json
from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    nonnegative_integer,
    required_text,
    unique_records,
)

from .benchmark import validate
from .budget import validate_budget

GATES = {
    "effective_tokens_per_second": {"loss", "grad", "recovery"},
    "goodput": {"quality", "tail_latency", "failure_rate"},
}


def _confirmation(evidence, devices, artifacts):
    exact_fields(
        evidence, {"screen_id", "confirmation_id", "checks", "benchmark"}, "evidence"
    )
    for field in ("screen_id", "confirmation_id"):
        artifact = required_text(evidence[field], field)
        if artifact in artifacts:
            raise ValueError("Duplicate screen or confirmation evidence")
        artifacts.add(artifact)
    record = evidence["benchmark"]
    if not isinstance(record, dict) or record.get("version") != 2:
        raise ValueError("Confirmation requires Benchmark v2")
    summary = validate(record)
    metric = summary["metric"]
    if metric not in GATES or summary["direction"] != "maximize":
        raise ValueError("Expected throughput or goodput maximization")
    if metric == "effective_tokens_per_second" and not any(
        item["metric"] == "peak_memory_bytes" and item["op"] == "<="
        for item in summary["constraints"]
    ):
        raise ValueError("Training requires a peak memory limit")
    checks = exact_fields(evidence["checks"], GATES[metric], "gates")
    if any(value not in ("passed", "failed", "unknown") for value in checks.values()):
        raise ValueError("Invalid gate status")
    baseline, candidate = record["arms"]
    if baseline["environment"]["device_count"] != devices:
        raise ValueError("Device count differs from replay")
    decision = comparison_decision(
        rejected=summary["decision"] == "rejected" or "failed" in checks.values(),
        uncertain=summary["decision"] == "inconclusive" or "unknown" in checks.values(),
    )
    # Independent baseline samples can vary, but the baseline identity cannot.
    contract = [
        record[key] for key in ("task_id", "workload", "measurement", "objective")
    ]
    contract.extend(
        [
            baseline["code_revision"],
            baseline["config_hash"].lower(),
            baseline["environment"],
        ]
    )
    identity = (candidate["code_revision"], candidate["config_hash"].lower())
    if identity == (baseline["code_revision"], baseline["config_hash"].lower()):
        raise ValueError("Candidate repeats baseline")
    return (
        contract,
        identity,
        {"decision": decision, "checks": checks, "comparison": summary},
    )


def _prefix(order, cost, decisions, budget, devices):
    elapsed = Decimal(0)
    visited = []
    confirmed = []
    stopped = None
    for key in order:
        end = elapsed + cost[key]
        if len(visited) >= budget["max_experiments"]:
            stopped = "max_experiments"
        elif end > Decimal(str(budget["max_wall_seconds"])):
            stopped = "max_wall_seconds"
        elif end * devices > Decimal(str(budget["max_device_hours"])) * 3600:
            stopped = "max_device_hours"
        if stopped:
            break
        visited.append(key)
        elapsed = end
        if decisions[key]["decision"] == "accepted":
            confirmed.append(key)
    hours = float(elapsed * devices / 3600)
    return {
        "visited": visited,
        "confirmed": confirmed,
        "wall_seconds": float(elapsed),
        "device_hours": hours,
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
        seconds = finite_number(row["seconds"], "estimated seconds")
        probability = finite_number(
            row["pass_probability"], "pass_probability", allow_zero=True
        )
        if probability > 1:
            raise ValueError("pass_probability exceeds one")
        key = row["id"]
        scores[key] = Decimal(str(probability)) / Decimal(str(seconds))
        if (
            seconds <= budget["max_wall_seconds"]
            and Decimal(str(seconds)) * devices
            <= Decimal(str(budget["max_device_hours"])) * 3600
        ):
            fits.add(key)
    order = sorted(scores, key=lambda key: (key not in fits, -scores[key]))
    return {
        "order": order,
        "next_candidate": next((k for k in order if k in fits), None),
    }


def replay(spec):
    exact_fields(spec, {"device_count", "budget", "trials", "forecast"}, "replay")
    devices = nonnegative_integer(spec["device_count"], "device_count", positive=True)
    validate_budget(spec["budget"], allow_zero=True)
    priority = recommend({k: spec[k] for k in ("device_count", "budget", "forecast")})[
        "order"
    ]
    decisions = {}
    cost = {}
    artifacts = set()
    identities = set()
    contract = None
    for trial in unique_records(
        spec["trials"], {"id", "status", "seconds", "evidence"}, "trial", "id"
    ):
        key = trial["id"]
        finite_number(trial["seconds"], "seconds")
        cost[key] = Decimal(str(trial["seconds"]))
        if trial["status"] in ("oom", "timeout", "failed"):
            if trial["evidence"] is not None:
                raise ValueError("Failed trial cannot carry confirmation")
            decisions[key] = {"decision": trial["status"]}
            continue
        if trial["status"] != "completed":
            raise ValueError("Unknown trial status")
        current, identity, decision = _confirmation(
            trial["evidence"], devices, artifacts
        )
        if contract is not None and contract != current:
            raise ValueError("Incompatible benchmark contracts or baselines")
        contract = current
        if identity in identities:
            raise ValueError("Duplicate candidate")
        identities.add(identity)
        decisions[key] = decision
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
