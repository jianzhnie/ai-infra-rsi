"""Compare kernel fusion traffic, launches, and forward/backward evidence."""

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
    "baseline_ms",
    "fused_ms",
    "baseline_bytes",
    "fused_bytes",
    "baseline_launches",
    "fused_launches",
    "forward_status",
    "backward_status",
}


def summarize_fusion(records: list[dict]) -> dict:
    if not isinstance(records, list) or not records:
        raise ValueError("Fusion analysis requires a nonempty record list")
    workloads = set()
    results = []
    for record in records:
        if not isinstance(record, dict) or set(record) != RECORD_FIELDS:
            raise ValueError("Fusion record has missing or unknown fields")
        if (
            not isinstance(record["workload_key"], str)
            or not record["workload_key"].strip()
        ):
            raise ValueError("workload_key is required")
        if record["workload_key"] in workloads:
            raise ValueError("Duplicate workload_key")
        workloads.add(record["workload_key"])
        baseline = finite_number(record["baseline_ms"], "baseline_ms")
        fused = finite_number(record["fused_ms"], "fused_ms")
        baseline_bytes = finite_number(record["baseline_bytes"], "baseline_bytes")
        fused_bytes = finite_number(record["fused_bytes"], "fused_bytes")
        for field in ("baseline_launches", "fused_launches"):
            if type(record[field]) is not int or record[field] < 1:
                raise ValueError(f"{field} must be a positive integer")
        if record["forward_status"] not in ("passed", "failed", "not_run"):
            raise ValueError("Invalid forward_status")
        if record["backward_status"] not in (
            "passed",
            "failed",
            "not_applicable",
            "not_run",
        ):
            raise ValueError("Invalid backward_status")
        if (
            "failed" in (record["forward_status"], record["backward_status"])
            or fused >= baseline
        ):
            decision = "rejected"
        elif "not_run" in (record["forward_status"], record["backward_status"]):
            decision = "inconclusive"
        else:
            decision = "accepted"
        results.append(
            {
                "workload_key": record["workload_key"],
                "speedup": baseline / fused,
                "bytes_saved": baseline_bytes - fused_bytes,
                "bytes_saved_ratio": (baseline_bytes - fused_bytes) / baseline_bytes,
                "launches_removed": record["baseline_launches"]
                - record["fused_launches"],
                "forward_status": record["forward_status"],
                "backward_status": record["backward_status"],
                "decision": decision,
                "scope": "kernel_local_not_end_to_end_acceptance",
            }
        )
    return {"record_count": len(results), "records": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    try:
        result = summarize_fusion(json.loads(args.records.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid fusion records: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
