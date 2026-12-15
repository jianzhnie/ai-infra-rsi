"""Summarize complete RL iterations from existing phase and sample records."""

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from autoresearch.performance.intervals import occupied_duration
    from autoresearch.performance.numbers import finite_number, nonnegative_integer
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autoresearch.performance.intervals import occupied_duration
    from autoresearch.performance.numbers import finite_number, nonnegative_integer

PHASES = {"rollout", "reward", "logprob", "update", "weight_sync"}
ITERATION_FIELDS = {
    "iteration_id",
    "policy_version",
    "start_ms",
    "end_ms",
    "generated_samples",
    "accepted_samples",
    "stale_samples",
    "phases",
}


def summarize_iterations(iterations: list[dict]) -> dict:
    if not isinstance(iterations, list) or not iterations:
        raise ValueError("RL analysis requires a nonempty iteration list")
    identifiers = set()
    results = []
    for iteration in iterations:
        if not isinstance(iteration, dict) or set(iteration) != ITERATION_FIELDS:
            raise ValueError("RL iteration has missing or unknown fields")
        if (
            not isinstance(iteration["iteration_id"], str)
            or not iteration["iteration_id"].strip()
        ):
            raise ValueError("iteration_id is required")
        if iteration["iteration_id"] in identifiers:
            raise ValueError("Duplicate iteration_id")
        identifiers.add(iteration["iteration_id"])
        nonnegative_integer(
            iteration["policy_version"], "policy_version", positive=True
        )
        iteration_start = finite_number(
            iteration["start_ms"], "iteration start_ms", allow_zero=True
        )
        iteration_end = finite_number(
            iteration["end_ms"], "iteration end_ms", allow_zero=True
        )
        if iteration_end <= iteration_start:
            raise ValueError("iteration end_ms must exceed start_ms")
        generated = nonnegative_integer(
            iteration["generated_samples"], "generated_samples"
        )
        accepted = nonnegative_integer(
            iteration["accepted_samples"], "accepted_samples"
        )
        stale = nonnegative_integer(iteration["stale_samples"], "stale_samples")
        if accepted + stale > generated:
            raise ValueError(
                "accepted_samples plus stale_samples cannot exceed generated_samples"
            )
        phases = iteration["phases"]
        if not isinstance(phases, dict) or set(phases) != PHASES:
            raise ValueError("RL iteration requires exactly the five documented phases")
        intervals = []
        phase_results = {}
        for name, phase in phases.items():
            if not isinstance(phase, dict) or set(phase) != {"start_ms", "end_ms"}:
                raise ValueError(f"Phase {name} requires start_ms and end_ms")
            start = finite_number(
                phase["start_ms"], f"{name} start_ms", allow_zero=True
            )
            end = finite_number(phase["end_ms"], f"{name} end_ms", allow_zero=True)
            if end <= start:
                raise ValueError(f"Phase {name} end_ms must exceed start_ms")
            if start < iteration_start or end > iteration_end:
                raise ValueError(
                    f"Phase {name} must stay within the iteration boundary"
                )
            intervals.append([start, end])
            phase_results[name] = {
                "start_ms": start,
                "end_ms": end,
                "duration_ms": end - start,
            }
        occupied_ms = occupied_duration(intervals)
        iteration_wall_ms = iteration_end - iteration_start
        idle_ms = iteration_wall_ms - occupied_ms
        results.append(
            {
                "iteration_id": iteration["iteration_id"],
                "policy_version": iteration["policy_version"],
                "iteration_wall_ms": iteration_wall_ms,
                "occupied_union_ms": occupied_ms,
                "idle_ms": idle_ms,
                "phases": phase_results,
                "generated_samples": generated,
                "accepted_samples": accepted,
                "stale_samples": stale,
                "accepted_samples_per_second": accepted * 1000 / iteration_wall_ms,
                "stale_sample_ratio": stale / generated if generated else None,
            }
        )
    return {"iteration_count": len(results), "iterations": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iterations", type=Path, help="JSON array of RL iterations")
    args = parser.parse_args()
    try:
        result = summarize_iterations(json.loads(args.iterations.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid RL iterations: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
