"""Evaluate precision candidates against quality, execution, speed, and memory gates."""

import argparse
import json
import math
import sys
from pathlib import Path

if __package__:
    from autoresearch.performance.numbers import finite_number
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autoresearch.performance.numbers import finite_number

RECORD_FIELDS = {
    "workload_key",
    "dtype",
    "baseline_ms",
    "candidate_ms",
    "baseline_quality",
    "candidate_quality",
    "quality_threshold",
    "quality_direction",
    "backend_verified",
    "actual_kernel_path",
    "peak_baseline_bytes",
    "peak_candidate_bytes",
}


def _quality(value, label: str, *, nullable: bool = False) -> float | None:
    if nullable and value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return float(value)


def summarize_quantization(records: list[dict]) -> dict:
    if not isinstance(records, list) or not records:
        raise ValueError("Quantization analysis requires a nonempty record list")
    workloads = set()
    results = []
    for record in records:
        if not isinstance(record, dict) or set(record) != RECORD_FIELDS:
            raise ValueError("Quantization record has missing or unknown fields")
        if (
            not isinstance(record["workload_key"], str)
            or not record["workload_key"].strip()
        ):
            raise ValueError("workload_key is required")
        if record["workload_key"] in workloads:
            raise ValueError("Duplicate workload_key")
        workloads.add(record["workload_key"])
        for field in ("dtype", "actual_kernel_path"):
            if not isinstance(record[field], str) or not record[field].strip():
                raise ValueError(f"{field} is required")
        baseline = finite_number(record["baseline_ms"], "baseline_ms")
        candidate = finite_number(record["candidate_ms"], "candidate_ms")
        baseline_quality = _quality(
            record["baseline_quality"], "baseline_quality", nullable=True
        )
        candidate_quality = _quality(
            record["candidate_quality"], "candidate_quality", nullable=True
        )
        threshold = _quality(record["quality_threshold"], "quality_threshold")
        if record["quality_direction"] not in ("maximize", "minimize"):
            raise ValueError("quality_direction must be maximize or minimize")
        if type(record["backend_verified"]) is not bool:
            raise ValueError("backend_verified must be boolean")
        baseline_bytes = finite_number(
            record["peak_baseline_bytes"], "peak_baseline_bytes"
        )
        candidate_bytes = finite_number(
            record["peak_candidate_bytes"], "peak_candidate_bytes"
        )
        quality_passed = None
        if candidate_quality is not None:
            quality_passed = (
                candidate_quality >= threshold
                if record["quality_direction"] == "maximize"
                else candidate_quality <= threshold
            )
        if (
            not record["backend_verified"]
            or quality_passed is False
            or candidate >= baseline
        ):
            decision = "rejected"
        elif quality_passed is None or baseline_quality is None:
            decision = "inconclusive"
        else:
            decision = "accepted"
        results.append(
            {
                "workload_key": record["workload_key"],
                "dtype": record["dtype"],
                "speedup": baseline / candidate,
                "quality_delta": candidate_quality - baseline_quality
                if candidate_quality is not None and baseline_quality is not None
                else None,
                "quality_gate_passed": quality_passed,
                "backend_verified": record["backend_verified"],
                "actual_kernel_path": record["actual_kernel_path"],
                "peak_memory_delta_bytes": candidate_bytes - baseline_bytes,
                "decision": decision,
            }
        )
    return {"record_count": len(results), "records": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    try:
        result = summarize_quantization(json.loads(args.records.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid quantization records: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
