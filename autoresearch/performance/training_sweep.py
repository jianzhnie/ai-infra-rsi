"""Aggregate synchronized update records before comparing training layouts."""

import math

from autoresearch.common.stats import linear_percentile
from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    nonnegative_integer,
    require_list_size,
    required_text,
    unique_records,
)

from .training import compute_utilization


def _summarize(run: dict, spec: dict) -> dict:
    peaks = spec["device_peak_flops_per_second"]
    duration = []
    samples = []
    model_flops = []
    tokens = 0
    max_memory = 0.0
    slow_ranks = set()
    fields = {
        "update_id",
        "rank_seconds",
        "effective_tokens",
        "theoretical_model_flops",
        "max_rank_memory_gib",
    }
    for update in unique_records(run["updates"], fields, "Update", "update_id"):
        times = update["rank_seconds"]
        if not isinstance(times, list) or len(times) != len(peaks):
            raise ValueError("rank_seconds requires one duration per allocated device")
        seconds = [finite_number(t, "rank_seconds") for t in times]
        elapsed = max(seconds)
        slow_ranks.update(
            rank for rank, value in enumerate(seconds) if value == elapsed
        )
        duration.append(elapsed)
        count = nonnegative_integer(
            update["effective_tokens"], "effective_tokens", positive=True
        )
        tokens += count
        model_flops.append(
            finite_number(update["theoretical_model_flops"], "theoretical_model_flops")
        )
        max_memory = max(
            max_memory,
            finite_number(update["max_rank_memory_gib"], "max_rank_memory_gib"),
        )
        samples.append(count / elapsed / len(peaks))

    ledger = compute_utilization(
        {
            "effective_tokens": tokens,
            "wall_seconds": math.fsum(duration),
            "theoretical_model_flops": math.fsum(model_flops),
            "actual_executed_flops": None,
            "device_peak_flops_per_second": peaks,
            "peak_source": spec["peak_source"],
        }
    )
    reasons = []
    if run["semantics"] not in ("passed", "failed", "unknown"):
        raise ValueError("Invalid semantics status")
    if run["semantics"] != "passed":
        reasons.append("semantics_" + run["semantics"])
    if max_memory > spec["memory_limit_gib"]:
        reasons.append("memory_limit")
    implausible = [
        update["update_id"]
        for update, work, seconds in zip(
            run["updates"], model_flops, duration, strict=True
        )
        if work > ledger["peak_flops_per_second_total"] * seconds
    ]
    if implausible or ledger["mfu"] > 1:
        reasons.append("audit_flops_or_peak")
    return {
        "label": run["label"],
        "utilization": ledger,
        "max_rank_memory_gib": max_memory,
        "update_p95_seconds": linear_percentile(duration, 0.95),
        "slowest_rank_ids_seen": sorted(slow_ranks),
        "tokens_per_second_per_device_samples": samples,
        "implausible_update_ids": implausible,
        "blocked_by": reasons,
    }


def summarize_training_sweep(spec: dict) -> dict:
    exact_fields(
        spec,
        {
            "workload_id",
            "device_peak_flops_per_second",
            "peak_source",
            "memory_limit_gib",
            "runs",
        },
        "Training sweep",
    )
    required_text(spec["workload_id"], "workload_id")
    require_list_size(spec["device_peak_flops_per_second"], "peaks", 1)
    finite_number(spec["memory_limit_gib"], "memory_limit_gib")
    results = []
    reference = None
    for run in unique_records(
        spec["runs"], {"label", "semantics", "updates"}, "Run", "label"
    ):
        result = _summarize(run, spec)
        # Fixed replay order matters even when the total work is unchanged.
        work = [
            (u["update_id"], u["effective_tokens"], u["theoretical_model_flops"])
            for u in run["updates"]
        ]
        if reference is None:
            reference = work
        elif work != reference:
            raise ValueError(
                "Runs must replay the same ordered updates, tokens and model FLOPs"
            )
        results.append(result)
    eligible = [row for row in results if not row["blocked_by"]]
    eligible.sort(
        key=lambda row: (
            -row["utilization"]["effective_tokens_per_second_per_device"],
            row["max_rank_memory_gib"],
            row["label"],
        )
    )
    return {
        "workload_id": spec["workload_id"],
        "runs": results,
        "retest_order": [row["label"] for row in eligible],
        "selection": "observed_throughput_requires_independent_confirmation",
    }
