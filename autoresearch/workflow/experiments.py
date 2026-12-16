"""Validate an experiment JSONL ledger and report budget stop conditions."""

import argparse
import json
from pathlib import Path

from autoresearch.validation import exact_fields, finite_number, required_text

from .budget import validate_budget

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


def validate_records(records: list[dict]) -> list[dict]:
    if not isinstance(records, list):
        raise ValueError("Experiment ledger must be a list")
    identifiers = set()
    for index, record in enumerate(records):
        exact_fields(record, FIELDS, f"Experiment {index}")
        identifier = required_text(record["experiment_id"], "experiment_id")
        if identifier in identifiers:
            raise ValueError("Duplicate experiment_id")
        parent = record["parent_id"]
        if parent is not None and required_text(parent, "parent_id") not in identifiers:
            raise ValueError("parent_id must reference an earlier experiment")
        identifiers.add(identifier)
        skills = record["skill_ids"]
        if not isinstance(skills, list) or not skills:
            raise ValueError("skill_ids must be a nonempty string list")
        for skill in skills:
            required_text(skill, "skill_ids")
        for field in (
            "hypothesis",
            "code_revision",
            "config_hash",
            "environment_hash",
            "workload_hash",
            "command_artifact",
            "rollback_ref",
            "status",
            "decision",
            "reason",
        ):
            required_text(record[field], field)
        if record["status"] not in STATUSES:
            raise ValueError("Invalid experiment status")
        if record["decision"] not in DECISIONS:
            raise ValueError("Invalid experiment decision")
        finite_number(record["device_hours"], "device_hours", allow_zero=True)
        finite_number(record["wall_seconds"], "wall_seconds", allow_zero=True)
        for field in ("metrics_artifact", "correctness_artifact"):
            if record["status"] == "passed" or record[field] is not None:
                required_text(record[field], field)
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
    validate_budget(budget, allow_zero=True)
    started = [record for record in records if record["status"] != "planned"]
    device_hours = sum(record["device_hours"] for record in started)
    wall_seconds = sum(record["wall_seconds"] for record in started)
    reasons = []
    if len(started) >= budget["max_experiments"]:
        reasons.append("experiment_limit_reached")
    if device_hours >= budget["max_device_hours"]:
        reasons.append("device_budget_reached")
    if wall_seconds >= budget["max_wall_seconds"]:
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
    parser = argparse.ArgumentParser(
        prog="python3 -m autoresearch.workflow.experiments", description=__doc__
    )
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--budget", type=Path)
    args = parser.parse_args()
    try:
        records = [
            json.loads(line)
            for line in args.ledger.read_text().splitlines()
            if line.strip()
        ]
        result = {"valid": True, "experiments": len(records)}
        if args.budget:
            result["budget"] = budget_status(
                records, json.loads(args.budget.read_text())
            )
        else:
            validate_records(records)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Invalid experiment ledger: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
