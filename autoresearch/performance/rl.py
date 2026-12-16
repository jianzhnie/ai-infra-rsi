"""RL rollout and complete-iteration summaries from offline records."""

from autoresearch.stats import ratio
from autoresearch.validation import (
    finite_number,
    nonnegative_integer,
    required_text,
    unique_records,
)

from .metrics import occupied_duration

ROLLOUT_RECORD_FIELDS = {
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
ITERATION_PHASES = {"rollout", "reward", "logprob", "update", "weight_sync"}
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


def _sample_counts(record: dict) -> tuple[int, int, int]:
    generated = nonnegative_integer(record["generated_samples"], "generated_samples")
    accepted = nonnegative_integer(record["accepted_samples"], "accepted_samples")
    stale = nonnegative_integer(record["stale_samples"], "stale_samples")
    if accepted + stale > generated:
        raise ValueError(
            "accepted_samples plus stale_samples cannot exceed generated_samples"
        )
    return generated, accepted, stale


def summarize_rollout(records: list[dict]) -> dict:
    if not isinstance(records, list) or not records:
        raise ValueError("Rollout analysis requires a nonempty record list")
    results = []
    for record in unique_records(
        records, ROLLOUT_RECORD_FIELDS, "Rollout record", "workload_key"
    ):
        for field in ("policy_version", "actor_devices", "rollout_devices"):
            nonnegative_integer(record[field], field, positive=True)
        wall = finite_number(record["wall_seconds"], "wall_seconds")
        generated, accepted, stale = _sample_counts(record)
        required_text(record["reward_semantics_hash"], "reward_semantics_hash")
        total_devices = record["actor_devices"] + record["rollout_devices"]
        device_hours = total_devices * wall / 3600
        results.append(
            {
                "workload_key": record["workload_key"],
                "policy_version": record["policy_version"],
                "total_devices": total_devices,
                "device_hours": device_hours,
                "generated_samples_per_second": generated / wall,
                "accepted_samples_per_second": accepted / wall,
                "accepted_samples_per_device_hour": accepted / device_hours,
                "stale_sample_ratio": ratio(stale, generated),
                "reward_semantics_hash": record["reward_semantics_hash"],
                "scope": "rollout_allocation_not_complete_iteration_acceptance",
            }
        )
    return {"record_count": len(results), "records": results}


def summarize_iterations(iterations: list[dict]) -> dict:
    if not isinstance(iterations, list) or not iterations:
        raise ValueError("RL analysis requires a nonempty iteration list")
    results = []
    for iteration in unique_records(
        iterations, ITERATION_FIELDS, "RL iteration", "iteration_id"
    ):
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
        generated, accepted, stale = _sample_counts(iteration)
        phases = iteration["phases"]
        if not isinstance(phases, dict) or set(phases) != ITERATION_PHASES:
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
                "stale_sample_ratio": ratio(stale, generated),
            }
        )
    return {"iteration_count": len(results), "iterations": results}
