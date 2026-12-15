"""Training throughput, parallelism, and MoE summaries from offline records."""

import math

from autoresearch.performance.metrics import finite_number, linear_percentile

MFU_INPUT_FIELDS = {
    "effective_tokens",
    "wall_seconds",
    "theoretical_model_flops",
    "actual_executed_flops",
    "device_peak_flops_per_second",
    "peak_source",
}
CP_RANK_FIELDS = {"rank", "query_tokens", "key_tokens", "causal_work_units"}
MOE_RECORD_FIELDS = {"expert", "rank", "node", "tokens"}


def compute_utilization(record: dict) -> dict:
    if not isinstance(record, dict) or set(record) != MFU_INPUT_FIELDS:
        raise ValueError("MFU input has missing or unknown fields")
    tokens = finite_number(record["effective_tokens"], "effective_tokens")
    wall_seconds = finite_number(record["wall_seconds"], "wall_seconds")
    theoretical = finite_number(
        record["theoretical_model_flops"], "theoretical_model_flops"
    )
    peaks = record["device_peak_flops_per_second"]
    if not isinstance(peaks, list) or not peaks:
        raise ValueError("device_peak_flops_per_second must be a nonempty list")
    peak_values = [
        finite_number(peak, f"device peak {index}") for index, peak in enumerate(peaks)
    ]
    if not isinstance(record["peak_source"], str) or not record["peak_source"].strip():
        raise ValueError("peak_source is required")
    peak_total = sum(peak_values)
    actual = record["actual_executed_flops"]
    if actual is None:
        hfu = None
        hfu_status = "unknown_actual_flops_not_measured"
    else:
        actual = finite_number(actual, "actual_executed_flops")
        if actual < theoretical:
            raise ValueError(
                "actual_executed_flops cannot be below theoretical model FLOPs"
            )
        hfu = actual / (wall_seconds * peak_total)
        hfu_status = "measured"
    return {
        "device_count": len(peak_values),
        "effective_tokens": tokens,
        "wall_seconds": wall_seconds,
        "effective_tokens_per_second": tokens / wall_seconds,
        "effective_tokens_per_second_per_device": tokens
        / wall_seconds
        / len(peak_values),
        "theoretical_flops_per_effective_token": theoretical / tokens,
        "mfu": theoretical / (wall_seconds * peak_total),
        "hfu": hfu,
        "hfu_status": hfu_status,
        "peak_flops_per_second_total": peak_total,
        "peak_source": record["peak_source"],
        "accounting": "theoretical_excludes_recompute;actual_includes_recompute",
    }


def summarize_context_parallel(record: dict) -> dict:
    if not isinstance(record, dict) or set(record) != {
        "sequence_tokens",
        "cp_size",
        "ranks",
    }:
        raise ValueError("CP input requires sequence_tokens, cp_size and ranks")
    for field in ("sequence_tokens", "cp_size"):
        if type(record[field]) is not int or record[field] < 1:
            raise ValueError(f"{field} must be a positive integer")
    ranks = record["ranks"]
    if not isinstance(ranks, list) or len(ranks) != record["cp_size"]:
        raise ValueError("ranks must contain exactly one record per CP rank")
    identifiers = set()
    query_total = 0
    work_values = []
    for rank in ranks:
        if not isinstance(rank, dict) or set(rank) != CP_RANK_FIELDS:
            raise ValueError("CP rank has missing or unknown fields")
        for field in CP_RANK_FIELDS:
            if type(rank[field]) is not int or rank[field] < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if rank["rank"] in identifiers:
            raise ValueError("Duplicate CP rank")
        identifiers.add(rank["rank"])
        if rank["query_tokens"] < 1 or rank["key_tokens"] < 1:
            raise ValueError("Each CP rank requires query and key tokens")
        query_total += rank["query_tokens"]
        work_values.append(rank["causal_work_units"])
    if identifiers != set(range(record["cp_size"])):
        raise ValueError("CP ranks must be numbered from zero to cp_size-1")
    if query_total != record["sequence_tokens"]:
        raise ValueError("query_tokens must sum to sequence_tokens")
    mean_work = sum(work_values) / len(work_values)
    return {
        "sequence_tokens": record["sequence_tokens"],
        "cp_size": record["cp_size"],
        "total_causal_work_units": sum(work_values),
        "work_max_over_mean": max(work_values) / mean_work if mean_work else None,
        "work_coefficient_of_variation": (
            (sum((value - mean_work) ** 2 for value in work_values) / len(work_values))
            ** 0.5
            / mean_work
            if mean_work
            else None
        ),
        "rank_work": [
            {"rank": rank["rank"], "causal_work_units": rank["causal_work_units"]}
            for rank in sorted(ranks, key=lambda item: item["rank"])
        ],
        "mask_position_correctness": "not_verified_by_statistics",
    }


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


def _token_distribution(values: list[int]) -> dict:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    maximum = max(values)
    return {
        "count": len(values),
        "total_tokens": sum(values),
        "mean_tokens": mean,
        "p95_tokens": linear_percentile(values, 0.95),
        "max_tokens": maximum,
        "max_over_mean": maximum / mean if mean else None,
        "coefficient_of_variation": math.sqrt(variance) / mean if mean else None,
    }


def summarize_load(records: list[dict]) -> dict:
    if not isinstance(records, list) or len(records) < 2:
        raise ValueError("MoE load analysis requires at least two experts")
    experts = set()
    rank_tokens = {}
    node_tokens = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != MOE_RECORD_FIELDS:
            raise ValueError("MoE load record has missing or unknown fields")
        for field in ("expert", "rank", "tokens"):
            if type(record[field]) is not int or record[field] < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if not isinstance(record["node"], str) or not record["node"].strip():
            raise ValueError("node is required")
        if record["expert"] in experts:
            raise ValueError("Each expert must have exactly one owning record")
        experts.add(record["expert"])
        rank_tokens[record["rank"]] = (
            rank_tokens.get(record["rank"], 0) + record["tokens"]
        )
        node_tokens[record["node"]] = (
            node_tokens.get(record["node"], 0) + record["tokens"]
        )
    expert_values = [record["tokens"] for record in records]
    return {
        "token_accounting": "post_routing_tokens_before_capacity_drop",
        "total_tokens": sum(expert_values),
        "experts": _token_distribution(expert_values),
        "ranks": _token_distribution(list(rank_tokens.values())),
        "nodes": [
            {"node": node, "tokens": tokens}
            for node, tokens in sorted(node_tokens.items())
        ],
        "hottest_experts": [
            {
                "expert": record["expert"],
                "rank": record["rank"],
                "tokens": record["tokens"],
            }
            for record in sorted(
                records, key=lambda item: (-item["tokens"], item["expert"])
            )[:5]
        ],
        "cross_node_traffic": "unknown_requires_source_rank_records",
    }
