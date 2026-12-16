"""Serving, KV-cache, capacity, and speculative-decoding offline summaries."""

import math

from autoresearch.performance.metrics import finite_number, sorted_percentile

REQUEST_FIELDS = {"request_id", "status", "ttft_ms", "latency_ms", "output_tokens"}
SLO_FIELDS = {"max_ttft_ms", "max_tpot_ms", "max_latency_ms"}
CURVE_SUMMARY_FIELDS = {
    "window_seconds",
    "request_count",
    "successful_requests",
    "failed_or_timeout_requests",
    "ttft_ms",
    "tpot_ms",
    "latency_ms",
    "tpot_excluded_single_token_requests",
    "output_tokens",
    "output_tokens_per_second",
    "goodput_requests_per_second",
    "slo",
}
CAPACITY_POINT_FIELDS = {
    "label",
    "device_count",
    "cost_per_device_hour",
    "goodput_requests_per_second",
    "output_tokens_per_second",
}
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


def _latency_summary(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "count": len(values),
        "p50": sorted_percentile(ordered, 0.50),
        "p95": sorted_percentile(ordered, 0.95),
        "p99": sorted_percentile(ordered, 0.99),
    }


def summarize_requests(requests: list[dict], window_seconds: float, slo: dict) -> dict:
    if not isinstance(requests, list) or not requests:
        raise ValueError("Serving analysis requires a nonempty request list")
    window_seconds = finite_number(window_seconds, "window_seconds")
    if not isinstance(slo, dict) or set(slo) != SLO_FIELDS:
        raise ValueError(
            "SLO requires exactly max_ttft_ms, max_tpot_ms and max_latency_ms"
        )
    limits = {
        field: finite_number(value, f"SLO {field}", allow_zero=True)
        if value is not None
        else None
        for field, value in slo.items()
    }
    identifiers = set()
    ttft = []
    tpot = []
    latency = []
    output_tokens = 0
    goodput_requests = 0
    failed_requests = 0
    excluded_tpot = 0
    for request in requests:
        if not isinstance(request, dict) or set(request) != REQUEST_FIELDS:
            raise ValueError("Serving request has missing or unknown fields")
        if (
            not isinstance(request["request_id"], str)
            or not request["request_id"].strip()
        ):
            raise ValueError("request_id is required")
        if request["request_id"] in identifiers:
            raise ValueError("Duplicate request_id")
        identifiers.add(request["request_id"])
        if request["status"] not in ("success", "failed", "timeout"):
            raise ValueError("Invalid request status")
        if request["status"] != "success":
            failed_requests += 1
            if any(
                request[field] is not None
                for field in REQUEST_FIELDS - {"request_id", "status"}
            ):
                raise ValueError(
                    "Failed and timeout requests must use null measurements"
                )
            continue
        request_ttft = finite_number(request["ttft_ms"], "ttft_ms", allow_zero=True)
        request_latency = finite_number(request["latency_ms"], "latency_ms")
        if request_ttft > request_latency:
            raise ValueError("ttft_ms cannot exceed latency_ms")
        tokens = request["output_tokens"]
        if type(tokens) is not int or tokens < 1:
            raise ValueError("Successful requests require at least one output token")
        output_tokens += tokens
        ttft.append(request_ttft)
        latency.append(request_latency)
        request_tpot = None
        if tokens > 1:
            request_tpot = (request_latency - request_ttft) / (tokens - 1)
            tpot.append(request_tpot)
        else:
            excluded_tpot += 1
        meets_slo = all(
            (
                request_ttft <= limits["max_ttft_ms"]
                if field == "max_ttft_ms"
                else request_latency <= limits["max_latency_ms"]
                if field == "max_latency_ms"
                else request_tpot is not None and request_tpot <= limits["max_tpot_ms"]
            )
            for field, limit in limits.items()
            if limit is not None
        )
        if meets_slo:
            goodput_requests += 1
    return {
        "window_seconds": window_seconds,
        "request_count": len(requests),
        "successful_requests": len(requests) - failed_requests,
        "failed_or_timeout_requests": failed_requests,
        "ttft_ms": _latency_summary(ttft),
        "tpot_ms": _latency_summary(tpot),
        "latency_ms": _latency_summary(latency),
        "tpot_excluded_single_token_requests": excluded_tpot,
        "output_tokens": output_tokens,
        "output_tokens_per_second": output_tokens / window_seconds,
        "goodput_requests_per_second": goodput_requests / window_seconds,
        "slo": limits,
    }


def _validate_latency_summary(value, label: str) -> None:
    if not isinstance(value, dict) or set(value) != {"count", "p50", "p95", "p99"}:
        raise ValueError(f"{label} must contain count, p50, p95 and p99")
    if type(value["count"]) is not int or value["count"] < 0:
        raise ValueError(f"{label} count must be nonnegative")
    percentiles = []
    for field in ("p50", "p95", "p99"):
        percentile = value[field]
        if percentile is None:
            if value["count"]:
                raise ValueError(f"{label} {field} is missing despite observations")
            percentiles.append(None)
        else:
            percentiles.append(
                finite_number(percentile, f"{label} {field}", allow_zero=True)
            )
    observed = [percentile for percentile in percentiles if percentile is not None]
    if observed != sorted(observed):
        raise ValueError(f"{label} percentiles must be ordered")


def summarize_curve(runs: list[dict]) -> dict:
    if not isinstance(runs, list) or len(runs) < 2:
        raise ValueError("Serving curve requires at least two measured load points")
    labels = set()
    points = []
    for run in runs:
        if not isinstance(run, dict) or set(run) != {
            "label",
            "arrival_rate_rps",
            "summary",
        }:
            raise ValueError("Curve point requires label, arrival_rate_rps and summary")
        if not isinstance(run["label"], str) or not run["label"].strip():
            raise ValueError("Curve label is required")
        if run["label"] in labels:
            raise ValueError("Duplicate curve label")
        labels.add(run["label"])
        arrival = finite_number(run["arrival_rate_rps"], "arrival_rate_rps")
        summary = run["summary"]
        if not isinstance(summary, dict) or set(summary) != CURVE_SUMMARY_FIELDS:
            raise ValueError(
                "Curve summary must be analyze_performance.py serving output"
            )
        if type(summary["request_count"]) is not int or summary["request_count"] < 1:
            raise ValueError("request_count must be positive")
        for field in ("successful_requests", "failed_or_timeout_requests"):
            if type(summary[field]) is not int or summary[field] < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if (
            summary["successful_requests"] + summary["failed_or_timeout_requests"]
            != summary["request_count"]
        ):
            raise ValueError("Request outcomes do not conserve request_count")
        window = finite_number(summary["window_seconds"], "window_seconds")
        for field in ("ttft_ms", "tpot_ms", "latency_ms"):
            _validate_latency_summary(summary[field], field)
        if summary["latency_ms"]["count"] != summary["successful_requests"]:
            raise ValueError("latency count must equal successful_requests")
        if summary["ttft_ms"]["count"] != summary["successful_requests"]:
            raise ValueError("TTFT count must equal successful_requests")
        goodput = finite_number(
            summary["goodput_requests_per_second"], "goodput", allow_zero=True
        )
        if goodput > summary["successful_requests"] / window:
            raise ValueError("goodput cannot exceed successful requests per second")
        output_tokens = summary["output_tokens"]
        if type(output_tokens) is not int or output_tokens < 0:
            raise ValueError("output_tokens must be a nonnegative integer")
        output_throughput = finite_number(
            summary["output_tokens_per_second"], "output throughput", allow_zero=True
        )
        if output_throughput != output_tokens / window:
            raise ValueError("output throughput does not match tokens and window")
        p99_latency = summary["latency_ms"]["p99"]
        if p99_latency is not None:
            p99_latency = finite_number(p99_latency, "latency p99")
        points.append(
            {
                "label": run["label"],
                "arrival_rate_rps": arrival,
                "goodput_requests_per_second": goodput,
                "goodput_over_arrival": goodput / arrival,
                "failed_or_timeout_ratio": summary["failed_or_timeout_requests"]
                / summary["request_count"],
                "output_tokens_per_second": output_throughput,
                "ttft_p99_ms": summary["ttft_ms"]["p99"],
                "tpot_p99_ms": summary["tpot_ms"]["p99"],
                "latency_p99_ms": p99_latency,
            }
        )
    points.sort(key=lambda point: (point["arrival_rate_rps"], point["label"]))
    best = max(
        points,
        key=lambda point: (
            point["goodput_requests_per_second"],
            -(
                point["latency_p99_ms"]
                if point["latency_p99_ms"] is not None
                else float("inf")
            ),
            point["arrival_rate_rps"],
        ),
    )
    return {
        "selection": "maximum_observed_slo_goodput_not_a_capacity_estimate",
        "best_observed_label": best["label"],
        "best_observed_goodput_requests_per_second": best[
            "goodput_requests_per_second"
        ],
        "points": points,
    }


def select_capacity(record: dict) -> dict:
    if not isinstance(record, dict) or set(record) != {"target_goodput_rps", "points"}:
        raise ValueError("Capacity input requires target_goodput_rps and points")
    target = finite_number(record["target_goodput_rps"], "target_goodput_rps")
    points = record["points"]
    if not isinstance(points, list) or not points:
        raise ValueError("Capacity analysis requires measured points")
    labels = set()
    results = []
    for point in points:
        if not isinstance(point, dict) or set(point) != CAPACITY_POINT_FIELDS:
            raise ValueError("Capacity point has missing or unknown fields")
        if not isinstance(point["label"], str) or not point["label"].strip():
            raise ValueError("Capacity label is required")
        if point["label"] in labels:
            raise ValueError("Duplicate capacity label")
        labels.add(point["label"])
        if type(point["device_count"]) is not int or point["device_count"] < 1:
            raise ValueError("device_count must be positive")
        cost = finite_number(
            point["cost_per_device_hour"], "cost_per_device_hour", allow_zero=True
        )
        goodput = finite_number(
            point["goodput_requests_per_second"], "goodput", allow_zero=True
        )
        output = finite_number(
            point["output_tokens_per_second"], "output_tokens_per_second"
        )
        hourly_cost = point["device_count"] * cost
        results.append(
            {
                "label": point["label"],
                "device_count": point["device_count"],
                "hourly_cost": hourly_cost,
                "goodput_requests_per_second": goodput,
                "goodput_per_device": goodput / point["device_count"],
                "cost_per_million_output_tokens": hourly_cost
                * 1_000_000
                / (output * 3600),
                "meets_target": goodput >= target,
            }
        )
    feasible = [point for point in results if point["meets_target"]]
    best = (
        min(
            feasible,
            key=lambda point: (
                point["hourly_cost"],
                point["device_count"],
                point["label"],
            ),
        )
        if feasible
        else None
    )
    return {
        "selection": "lowest_cost_measured_point_not_capacity_extrapolation",
        "target_goodput_rps": target,
        "selected_label": best["label"] if best else None,
        "status": "selected" if best else "no_measured_point_meets_target",
        "points": results,
    }


def summarize_kv_cache(record: dict) -> dict:
    if not isinstance(record, dict) or set(record) != {"block_size", "requests"}:
        raise ValueError("KV analysis requires block_size and requests")
    block_size = record["block_size"]
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    requests = record["requests"]
    if not isinstance(requests, list) or not requests:
        raise ValueError("KV analysis requires a nonempty request list")
    identifiers = set()
    prefix = cached = sequence = allocated_blocks = 0
    for request in requests:
        if not isinstance(request, dict) or set(request) != KV_REQUEST_FIELDS:
            raise ValueError("KV request has missing or unknown fields")
        if (
            not isinstance(request["request_id"], str)
            or not request["request_id"].strip()
        ):
            raise ValueError("request_id is required")
        if request["request_id"] in identifiers:
            raise ValueError("Duplicate request_id")
        identifiers.add(request["request_id"])
        for field in KV_REQUEST_FIELDS - {"request_id"}:
            if type(request[field]) is not int or request[field] < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if request["cached_prefix_tokens"] > request["prefix_tokens"]:
            raise ValueError("cached_prefix_tokens cannot exceed prefix_tokens")
        if request["prefix_tokens"] > request["sequence_tokens"]:
            raise ValueError("prefix_tokens cannot exceed sequence_tokens")
        if request["sequence_tokens"] < 1 or request["allocated_blocks"] < 1:
            raise ValueError("Requests require sequence tokens and allocated blocks")
        required_blocks = math.ceil(request["sequence_tokens"] / block_size)
        if request["allocated_blocks"] < required_blocks:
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
        "prefix_hit_ratio": cached / prefix if prefix else None,
        "sequence_tokens": sequence,
        "allocated_blocks": allocated_blocks,
        "allocated_tokens": allocated_tokens,
        "unused_allocated_tokens": allocated_tokens - sequence,
        "block_utilization": sequence / allocated_tokens,
        "cache_correctness": "not_verified_by_statistics",
    }


def summarize_speculative(records: list[dict]) -> dict:
    if not isinstance(records, list) or not records:
        raise ValueError("Speculative analysis requires a nonempty record list")
    workloads = set()
    results = []
    for record in records:
        if not isinstance(record, dict) or set(record) != SPECULATIVE_RECORD_FIELDS:
            raise ValueError("Speculative record has missing or unknown fields")
        if (
            not isinstance(record["workload_key"], str)
            or not record["workload_key"].strip()
        ):
            raise ValueError("workload_key is required")
        if record["workload_key"] in workloads:
            raise ValueError("Duplicate workload_key")
        workloads.add(record["workload_key"])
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
        if record["outputs_match"] not in (True, False, None):
            raise ValueError("outputs_match must be true, false or null")
        if record["outputs_match"] is None:
            decision = "inconclusive"
        elif not record["outputs_match"] or speculative >= baseline:
            decision = "rejected"
        else:
            decision = "accepted"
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
