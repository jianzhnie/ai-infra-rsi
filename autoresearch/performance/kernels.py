"""Kernel, graph-replay, and precision comparisons from offline measurements."""

from autoresearch.decisions import comparison_decision, speedup_decision
from autoresearch.validation import (
    finite_number,
    finite_value,
    nonnegative_integer,
    required_text,
    unique_records,
)

GRAPH_RECORD_FIELDS = {
    "shape_key",
    "eager_ms",
    "replay_ms",
    "capture_ms",
    "fallback_count",
    "peak_eager_bytes",
    "peak_graph_bytes",
    "outputs_match",
}
FUSION_RECORD_FIELDS = {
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
QUANTIZATION_RECORD_FIELDS = {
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


def summarize_graph(records: list[dict]) -> dict:
    if not isinstance(records, list) or not records:
        raise ValueError("Graph analysis requires a nonempty record list")
    results = []
    for record in unique_records(
        records, GRAPH_RECORD_FIELDS, "Graph record", "shape_key"
    ):
        eager = finite_number(record["eager_ms"], "eager_ms")
        replay = finite_number(record["replay_ms"], "replay_ms")
        capture = finite_number(record["capture_ms"], "capture_ms", allow_zero=True)
        nonnegative_integer(record["fallback_count"], "fallback_count")
        eager_bytes = finite_number(record["peak_eager_bytes"], "peak_eager_bytes")
        graph_bytes = finite_number(record["peak_graph_bytes"], "peak_graph_bytes")
        decision = speedup_decision(record["outputs_match"], eager, replay)
        results.append(
            {
                "shape_key": record["shape_key"],
                "replay_speedup": eager / replay,
                "capture_ms": capture,
                "capture_amortization": "not_included_in_steady_state_speedup",
                "fallback_count": record["fallback_count"],
                "peak_memory_delta_bytes": graph_bytes - eager_bytes,
                "outputs_match": record["outputs_match"],
                "decision": decision,
            }
        )
    return {
        "scope": "shape_local_microbenchmark_not_end_to_end_acceptance",
        "record_count": len(results),
        "records": results,
    }


def summarize_fusion(records: list[dict]) -> dict:
    if not isinstance(records, list) or not records:
        raise ValueError("Fusion analysis requires a nonempty record list")
    results = []
    for record in unique_records(
        records, FUSION_RECORD_FIELDS, "Fusion record", "workload_key"
    ):
        baseline = finite_number(record["baseline_ms"], "baseline_ms")
        fused = finite_number(record["fused_ms"], "fused_ms")
        baseline_bytes = finite_number(record["baseline_bytes"], "baseline_bytes")
        fused_bytes = finite_number(record["fused_bytes"], "fused_bytes")
        for field in ("baseline_launches", "fused_launches"):
            nonnegative_integer(record[field], field, positive=True)
        if record["forward_status"] not in ("passed", "failed", "not_run"):
            raise ValueError("Invalid forward_status")
        if record["backward_status"] not in (
            "passed",
            "failed",
            "not_applicable",
            "not_run",
        ):
            raise ValueError("Invalid backward_status")
        statuses = (record["forward_status"], record["backward_status"])
        decision = comparison_decision(
            rejected="failed" in statuses or fused >= baseline,
            uncertain="not_run" in statuses,
        )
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


def _quality(value, label: str, *, nullable: bool = False) -> float | None:
    if nullable and value is None:
        return None
    return finite_value(value, label)


def summarize_quantization(records: list[dict]) -> dict:
    if not isinstance(records, list) or not records:
        raise ValueError("Quantization analysis requires a nonempty record list")
    results = []
    for record in unique_records(
        records, QUANTIZATION_RECORD_FIELDS, "Quantization record", "workload_key"
    ):
        for field in ("dtype", "actual_kernel_path"):
            required_text(record[field], field)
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
        decision = comparison_decision(
            rejected=not record["backend_verified"]
            or quality_passed is False
            or candidate >= baseline,
            uncertain=quality_passed is None or baseline_quality is None,
        )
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
