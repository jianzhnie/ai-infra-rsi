"""Compare RL rollout accepted-sample throughput per allocated device-hour."""

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from autoresearch.performance.numbers import finite_number
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autoresearch.performance.numbers import finite_number

RECORD_FIELDS = {
    "workload_key",
    "policy_version",
    "actor_devices",
    "rollout_devices",
    "wall_seconds",
    "generated_samples",
    "accepted_samples",
    "stale_samples",
    "reward_semantics_hash",
}


def summarize_rollout(records: list[dict]) -> dict:
    if not isinstance(records, list) or not records:
        raise ValueError("Rollout analysis requires a nonempty record list")
    workloads = set()
    results = []
    for record in records:
        if not isinstance(record, dict) or set(record) != RECORD_FIELDS:
            raise ValueError("Rollout record has missing or unknown fields")
        if (
            not isinstance(record["workload_key"], str)
            or not record["workload_key"].strip()
        ):
            raise ValueError("workload_key is required")
        if record["workload_key"] in workloads:
            raise ValueError("Duplicate workload_key")
        workloads.add(record["workload_key"])
        for field in ("policy_version", "actor_devices", "rollout_devices"):
            if type(record[field]) is not int or record[field] < 1:
                raise ValueError(f"{field} must be a positive integer")
        wall = finite_number(record["wall_seconds"], "wall_seconds")
        for field in ("generated_samples", "accepted_samples", "stale_samples"):
            if type(record[field]) is not int or record[field] < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if (
            record["accepted_samples"] + record["stale_samples"]
            > record["generated_samples"]
        ):
            raise ValueError(
                "accepted_samples plus stale_samples cannot exceed generated_samples"
            )
        if (
            not isinstance(record["reward_semantics_hash"], str)
            or not record["reward_semantics_hash"].strip()
        ):
            raise ValueError("reward_semantics_hash is required")
        total_devices = record["actor_devices"] + record["rollout_devices"]
        device_hours = total_devices * wall / 3600
        results.append(
            {
                "workload_key": record["workload_key"],
                "policy_version": record["policy_version"],
                "total_devices": total_devices,
                "device_hours": device_hours,
                "generated_samples_per_second": record["generated_samples"] / wall,
                "accepted_samples_per_second": record["accepted_samples"] / wall,
                "accepted_samples_per_device_hour": record["accepted_samples"]
                / device_hours,
                "stale_sample_ratio": record["stale_samples"]
                / record["generated_samples"]
                if record["generated_samples"]
                else None,
                "reward_semantics_hash": record["reward_semantics_hash"],
                "scope": "rollout_allocation_not_complete_iteration_acceptance",
            }
        )
    return {"record_count": len(results), "records": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    try:
        result = summarize_rollout(json.loads(args.records.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid rollout records: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
