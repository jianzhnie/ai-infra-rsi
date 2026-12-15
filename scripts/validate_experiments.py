"""Validate an experiment JSONL ledger and report budget stop conditions."""

import argparse
import json
import math
from pathlib import Path

STATUSES = {"planned", "running", "passed", "failed", "blocked", "inconclusive"}
DECISIONS = {"accepted", "rejected", "not_decided"}
FIELDS = {
    "experiment_id",
    "parent_id",
    "hypothesis",
    "skill_ids",
    "code_revision",
    "config_hash",
    "environment_hash",
    "workload_hash",
    "command_artifact",
    "status",
    "metrics_artifact",
    "correctness_artifact",
    "device_hours",
    "wall_seconds",
    "decision",
    "reason",
    "rollback_ref",
}


def _text(record: dict, field: str, *, nullable: bool = False) -> None:
    value = record.get(field)
    if nullable and value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {field}")


def _cost(value, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return float(value)


def validate_records(records: list[dict]) -> list[dict]:
    if not isinstance(records, list):
        raise ValueError("Experiment ledger must be a list")
    identifiers = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict) or set(record) != FIELDS:
            raise ValueError(f"Experiment {index} has missing or unknown fields")
        _text(record, "experiment_id")
        if record["experiment_id"] in identifiers:
            raise ValueError("Duplicate experiment_id")
        _text(record, "parent_id", nullable=True)
        if record["parent_id"] is not None and record["parent_id"] not in identifiers:
            raise ValueError("parent_id must reference an earlier experiment")
        identifiers.add(record["experiment_id"])
        _text(record, "hypothesis")
        if (
            not isinstance(record["skill_ids"], list)
            or not record["skill_ids"]
            or any(
                not isinstance(item, str) or not item.strip()
                for item in record["skill_ids"]
            )
        ):
            raise ValueError("skill_ids must be a nonempty string list")
        for field in (
            "code_revision",
            "config_hash",
            "environment_hash",
            "workload_hash",
            "command_artifact",
            "rollback_ref",
        ):
            _text(record, field)
        if record["status"] not in STATUSES:
            raise ValueError("Invalid experiment status")
        if record["decision"] not in DECISIONS:
            raise ValueError("Invalid experiment decision")
        _cost(record["device_hours"], "device_hours")
        _cost(record["wall_seconds"], "wall_seconds")
        _text(record, "reason")
        if record["status"] == "passed":
            _text(record, "metrics_artifact")
            _text(record, "correctness_artifact")
        else:
            _text(record, "metrics_artifact", nullable=True)
            _text(record, "correctness_artifact", nullable=True)
        if (
            record["status"] in ("planned", "running")
            and record["decision"] != "not_decided"
        ):
            raise ValueError("Unfinished experiments must have not_decided")
        if record["status"] in ("failed", "blocked", "inconclusive") and record[
            "reason"
        ].strip().lower() in ("none", "n/a", "unknown"):
            raise ValueError(
                "Failed, blocked and inconclusive experiments need a specific reason"
            )
    return records


def budget_status(records: list[dict], budget: dict) -> dict:
    validate_records(records)
    if not isinstance(budget, dict) or set(budget) != {
        "max_experiments",
        "max_device_hours",
        "max_wall_seconds",
    }:
        raise ValueError("Budget requires exactly three documented limits")
    max_experiments = budget["max_experiments"]
    if type(max_experiments) is not int or max_experiments < 1:
        raise ValueError("max_experiments must be a positive integer")
    max_device_hours = _cost(budget["max_device_hours"], "max_device_hours")
    max_wall_seconds = _cost(budget["max_wall_seconds"], "max_wall_seconds")
    started = [record for record in records if record["status"] != "planned"]
    device_hours = sum(record["device_hours"] for record in started)
    wall_seconds = sum(record["wall_seconds"] for record in started)
    reasons = []
    if len(started) >= max_experiments:
        reasons.append("experiment_limit_reached")
    if device_hours >= max_device_hours:
        reasons.append("device_budget_reached")
    if wall_seconds >= max_wall_seconds:
        reasons.append("wall_budget_reached")
    if any(record["status"] == "running" for record in records):
        reasons.append("experiment_already_running")
    return {
        "can_start": not reasons,
        "stop_reasons": reasons,
        "started_experiments": len(started),
        "device_hours": device_hours,
        "wall_seconds": wall_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--budget", type=Path)
    args = parser.parse_args()
    try:
        records = [
            json.loads(line)
            for line in args.ledger.read_text().splitlines()
            if line.strip()
        ]
        validate_records(records)
        result = {"valid": True, "experiments": len(records)}
        if args.budget:
            result["budget"] = budget_status(
                records, json.loads(args.budget.read_text())
            )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid experiment ledger: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
