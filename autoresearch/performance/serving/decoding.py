"""KV cache allocation and speculative decoding."""

from autoresearch.common.decisions import speedup_decision
from autoresearch.common.stats import ratio
from autoresearch.common.validation import (
    finite_number,
    nonnegative_integer,
    unique_records,
)

KV_REQUEST_FIELDS = {
    "request_id",
    "prefix_tokens",
    "cached_prefix_tokens",
    "sequence_tokens",
    "allocated_blocks",
}
SPECULATIVE_RECORD_FIELDS = {
    "workload_key",
    "baseline_ms",
    "speculative_ms",
    "drafted_tokens",
    "accepted_draft_tokens",
    "target_forward_calls",
    "outputs_match",
}


def summarize_kv_cache(record: dict) -> dict:
    if not isinstance(record, dict) or set(record) != {"block_size", "requests"}:
        raise ValueError("KV analysis requires block_size and requests")
    block_size = nonnegative_integer(record["block_size"], "block_size", positive=True)
    requests = record["requests"]
    prefix = cached = sequence = allocated_blocks = 0
    for request in unique_records(
        requests, KV_REQUEST_FIELDS, "KV request", "request_id"
    ):
        for field in KV_REQUEST_FIELDS - {"request_id"}:
            nonnegative_integer(request[field], field)
        if request["cached_prefix_tokens"] > request["prefix_tokens"]:
            raise ValueError("cached_prefix_tokens cannot exceed prefix_tokens")
        if request["prefix_tokens"] > request["sequence_tokens"]:
            raise ValueError("prefix_tokens cannot exceed sequence_tokens")
        if request["sequence_tokens"] < 1 or request["allocated_blocks"] < 1:
            raise ValueError("Requests require sequence tokens and allocated blocks")
        if request["allocated_blocks"] * block_size < request["sequence_tokens"]:
            raise ValueError("allocated_blocks cannot hold sequence_tokens")
        prefix += request["prefix_tokens"]
        cached += request["cached_prefix_tokens"]
        sequence += request["sequence_tokens"]
        allocated_blocks += request["allocated_blocks"]
    allocated_tokens = allocated_blocks * block_size
    return {
        "request_count": len(requests),
        "block_size": block_size,
        "prefix_tokens": prefix,
        "cached_prefix_tokens": cached,
        "prefix_hit_ratio": ratio(cached, prefix),
        "sequence_tokens": sequence,
        "allocated_blocks": allocated_blocks,
        "allocated_tokens": allocated_tokens,
        "unused_allocated_tokens": allocated_tokens - sequence,
        "block_utilization": sequence / allocated_tokens,
        "cache_correctness": "not_verified_by_statistics",
    }


def summarize_speculative(records: list[dict]) -> dict:
    results = []
    for record in unique_records(
        records, SPECULATIVE_RECORD_FIELDS, "Speculative record", "workload_key"
    ):
        baseline = finite_number(record["baseline_ms"], "baseline_ms")
        speculative = finite_number(record["speculative_ms"], "speculative_ms")
        if type(record["drafted_tokens"]) is not int or record["drafted_tokens"] < 1:
            raise ValueError("drafted_tokens must be positive")
        accepted = record["accepted_draft_tokens"]
        if (
            type(accepted) is not int
            or accepted < 0
            or accepted > record["drafted_tokens"]
        ):
            raise ValueError(
                "accepted_draft_tokens must be between zero and drafted_tokens"
            )
        if (
            type(record["target_forward_calls"]) is not int
            or record["target_forward_calls"] < 1
        ):
            raise ValueError("target_forward_calls must be positive")
        decision = speedup_decision(record["outputs_match"], baseline, speculative)
        results.append(
            {
                "workload_key": record["workload_key"],
                "draft_acceptance_rate": accepted / record["drafted_tokens"],
                "accepted_draft_tokens_per_target_call": accepted
                / record["target_forward_calls"],
                "end_to_end_speedup": baseline / speculative,
                "cost_accounting": "speculative_ms_must_include_draft_target_verification_and_overhead",
                "outputs_match": record["outputs_match"],
                "decision": decision,
            }
        )
    return {"record_count": len(results), "records": results}
