"""Kernel, graph-replay, and precision comparisons from offline measurements."""

import math
from fractions import Fraction

from autoresearch.common.decisions import comparison_decision, speedup_decision
from autoresearch.common.validation import (
    exact_fields,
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
    results = []
    for record in unique_records(
        records, GRAPH_RECORD_FIELDS, "Graph record", "shape_key"
    ):
        eager = finite_number(record["eager_ms"], "eager_ms")
        replay = finite_number(record["replay_ms"], "replay_ms")
        capture = finite_number(record["capture_ms"], "capture_ms", allow_zero=True)
        nonnegative_integer(record["fallback_count"], "fallback_count")
        eager_bytes = nonnegative_integer(
            record["peak_eager_bytes"], "peak_eager_bytes", positive=True
        )
        graph_bytes = nonnegative_integer(
            record["peak_graph_bytes"], "peak_graph_bytes", positive=True
        )
        # Decimal input timings can be exactly on a replay-count boundary.
        break_even = None
        if eager > replay:
            saving = Fraction(str(eager)) - Fraction(str(replay))
            break_even = math.ceil(Fraction(str(capture)) / saving)
        decision = speedup_decision(record["outputs_match"], eager, replay)
        results.append(
            {
                "shape_key": record["shape_key"],
                "replay_speedup": eager / replay,
                "capture_ms": capture,
                "break_even_replays": break_even,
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


def summarize_fusion(records: list[dict] | dict) -> dict:
    mode = None
    if isinstance(records, dict):
        exact_fields(records, {"mode", "records"}, "Fusion input")
        mode = records["mode"]
        if mode not in ("training", "inference"):
            raise ValueError("Fusion mode must be training or inference")
        records = records["records"]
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
        skipped = record["backward_status"] == "not_applicable"
        decision = comparison_decision(
            rejected="failed" in statuses
            or fused >= baseline
            or (skipped and mode == "training"),
            uncertain="not_run" in statuses or (skipped and mode is None),
        )
        results.append(
            {
                "workload_key": record["workload_key"],
                "mode": mode,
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


def _quality_gate(record: dict, field: str, threshold: float) -> bool | None:
    if record[field] is None:
        return None
    score = finite_value(record[field], field)
    if record["quality_direction"] == "maximize":
        return score >= threshold
    return score <= threshold


def summarize_quantization(records: list[dict]) -> dict:
    results = []
    for record in unique_records(
        records, QUANTIZATION_RECORD_FIELDS, "Quantization record", "workload_key"
    ):
        for field in ("dtype", "actual_kernel_path"):
            required_text(record[field], field)
        baseline = finite_number(record["baseline_ms"], "baseline_ms")
        candidate = finite_number(record["candidate_ms"], "candidate_ms")
        threshold = finite_value(record["quality_threshold"], "quality_threshold")
        if record["quality_direction"] not in ("maximize", "minimize"):
            raise ValueError("quality_direction must be maximize or minimize")
        if type(record["backend_verified"]) is not bool:
            raise ValueError("backend_verified must be boolean")
        baseline_bytes = nonnegative_integer(
            record["peak_baseline_bytes"], "peak_baseline_bytes", positive=True
        )
        candidate_bytes = nonnegative_integer(
            record["peak_candidate_bytes"], "peak_candidate_bytes", positive=True
        )
        baseline_passed = _quality_gate(record, "baseline_quality", threshold)
        quality_passed = _quality_gate(record, "candidate_quality", threshold)
        gates = (baseline_passed, quality_passed)
        decision = comparison_decision(
            rejected=not record["backend_verified"]
            or False in gates
            or candidate >= baseline,
            uncertain=None in gates,
        )
        results.append(
            {
                "workload_key": record["workload_key"],
                "dtype": record["dtype"],
                "speedup": baseline / candidate,
                "scope": "workload_local_not_end_to_end_acceptance",
                "quality_delta": record["candidate_quality"]
                - record["baseline_quality"]
                if None not in gates
                else None,
                "baseline_quality_gate_passed": baseline_passed,
                "quality_gate_passed": quality_passed,
                "backend_verified": record["backend_verified"],
                "actual_kernel_path": record["actual_kernel_path"],
                "peak_memory_delta_bytes": candidate_bytes - baseline_bytes,
                "decision": decision,
            }
        )
    return {"record_count": len(results), "records": results}


def compare_gemm(baseline, candidate):
    """Show matched local deltas. These samples cannot establish a caller win."""
    from autoresearch.benchmarks.evidence import summarize

    before, after = summarize(baseline), summarize(candidate)
    if before["environment"] != after["environment"] or len(before["cases"]) != len(
        after["cases"]
    ):
        raise ValueError("GEMM environments or case counts differ")
    comparisons = []
    for a, b in zip(before["cases"], after["cases"], strict=True):
        for key in ("case_id", "m", "n", "k_per_rank", "seed", "layout", "timer"):
            if a[key] != b[key]:
                raise ValueError(f"GEMM cases differ in {key}")
        for left, right in zip(a["variants"], b["variants"], strict=True):
            result = {"case_id": a["case_id"], "variant": left["name"]}
            for metric in ("median", "p99"):
                speedup = left["latency_us"][metric] / right["latency_us"][metric]
                result[metric + "_speedup"] = finite_number(speedup, "speedup")
            comparisons.append(result)

    def intervals(run):
        for case in run["cases"]:
            for variant in case["variants"]:
                for rank in variant["ranks"]:
                    yield rank["elapsed_ms"]

    if all(
        a == b for a, b in zip(intervals(baseline), intervals(candidate), strict=True)
    ):
        raise ValueError(
            "Identical GEMM timing matrices cannot establish independent runs"
        )
    return {
        "scope": before["scope"],
        "baseline": before,
        "candidate": after,
        "comparisons": comparisons,
    }
