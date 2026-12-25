"""Aggregate individual request outcomes under a fixed SLO."""

from autoresearch.common.stats import sorted_percentile
from autoresearch.common.validation import (
    finite_number,
    unique_records,
)

REQUEST_FIELDS = {"request_id", "status", "ttft_ms", "latency_ms", "output_tokens"}
SLO_FIELDS = {"max_ttft_ms", "max_tpot_ms", "max_latency_ms"}


def _latency_summary(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "count": len(values),
        "p50": sorted_percentile(ordered, 0.50),
        "p95": sorted_percentile(ordered, 0.95),
        "p99": sorted_percentile(ordered, 0.99),
    }


def validate_slo(slo: dict) -> dict:
    if not isinstance(slo, dict) or set(slo) != SLO_FIELDS:
        raise ValueError(
            "SLO requires exactly max_ttft_ms, max_tpot_ms and max_latency_ms"
        )
    return {
        field: finite_number(value, f"SLO {field}", allow_zero=True)
        if value is not None
        else None
        for field, value in slo.items()
    }


def summarize_requests(requests: list[dict], window_seconds: float, slo: dict) -> dict:
    return summarize_with_count(requests, window_seconds, slo)[0]


def summarize_with_count(
    requests: list[dict], window_seconds: float, slo: dict
) -> tuple[dict, int]:
    """Preserve the public curve schema and expose the exact passing count to sweeps."""
    window_seconds = finite_number(window_seconds, "window_seconds")
    limits = validate_slo(slo)
    ttft = []
    tpot = []
    latency = []
    output_tokens = 0
    goodput_requests = 0
    failed_requests = 0
    excluded_tpot = 0
    for request in unique_records(
        requests, REQUEST_FIELDS, "Serving request", "request_id"
    ):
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
        if request_latency > window_seconds * 1000:
            raise ValueError("Successful request latency exceeds the drained window")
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
        measured = {
            "max_ttft_ms": request_ttft,
            "max_latency_ms": request_latency,
            "max_tpot_ms": request_tpot,
        }
        if all(
            limit is None or (measured[field] is not None and measured[field] <= limit)
            for field, limit in limits.items()
        ):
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
    }, goodput_requests
