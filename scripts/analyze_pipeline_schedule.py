"""Estimate pipeline critical-path bounds from measured stage and update times."""

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from autoresearch.performance.numbers import finite_number
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autoresearch.performance.numbers import finite_number


def summarize_pipeline(record: dict) -> dict:
    if not isinstance(record, dict) or set(record) != {
        "micro_batches",
        "stage_times_ms",
        "measured_update_ms",
    }:
        raise ValueError(
            "Pipeline input requires micro_batches, stage_times_ms and measured_update_ms"
        )
    if type(record["micro_batches"]) is not int or record["micro_batches"] < 1:
        raise ValueError("micro_batches must be a positive integer")
    stage_values = record["stage_times_ms"]
    if not isinstance(stage_values, list) or len(stage_values) < 2:
        raise ValueError("Pipeline analysis requires at least two stages")
    stages = [finite_number(value, "stage time") for value in stage_values]
    update = finite_number(record["measured_update_ms"], "measured_update_ms")
    critical_path_lower_bound = max(stages) * record["micro_batches"]
    if update < critical_path_lower_bound:
        raise ValueError("measured_update_ms is below the critical-path lower bound")
    overhead = update - critical_path_lower_bound
    mean_stage = sum(stages) / len(stages)
    return {
        "stage_count": len(stages),
        "micro_batches": record["micro_batches"],
        "measured_update_ms": update,
        "critical_path_lower_bound_ms": critical_path_lower_bound,
        "non_compute_overhead_ms": overhead,
        "non_compute_overhead_ratio": overhead / update,
        "stage_max_over_mean": max(stages) / mean_stage,
        "accounting": "max_stage_times_micro_batches_is_lower_bound_not_exact_bubble",
        "overhead_components": "fill_drain_communication_load_imbalance_and_other_unmeasured",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    try:
        result = summarize_pipeline(json.loads(args.record.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid pipeline record: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
