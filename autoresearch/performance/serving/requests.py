"""Summarize request latency and compare load points under one SLO."""

from autoresearch.common.stats import sorted_percentile
from autoresearch.common.validation import (
    finite_number,
    nonnegative_integer,
    unique_records,
)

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


def _latency_summary(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "count": len(values),
        "p50": sorted_percentile(ordered, 0.50),
        "p95": sorted_percentile(ordered, 0.95),
        "p99": sorted_percentile(ordered, 0.99),
    }


def _validate_slo(slo: dict) -> dict:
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
    limits = _validate_slo(slo)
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


def _validate_latency_summary(value, label: str) -> None:
    if not isinstance(value, dict) or set(value) != {"count", "p50", "p95", "p99"}:
        raise ValueError(f"{label} must contain count, p50, p95 and p99")
    count = nonnegative_integer(value["count"], f"{label} count")
    fields = ("p50", "p95", "p99")
    if not count:
        if any(value[field] is not None for field in fields):
            raise ValueError(f"{label} percentiles must be null without observations")
        return
    observed = [
        finite_number(
            value[field], f"{label} {field}", allow_zero=label != "latency_ms"
        )
        for field in fields
    ]
    if observed != sorted(observed):
        raise ValueError(f"{label} percentiles must be ordered")


def summarize_curve(runs: list[dict]) -> dict:
    points = []
    curve_slo = None
    for run in unique_records(
        runs,
        {"label", "arrival_rate_rps", "summary"},
        "Curve point",
        "label",
        minimum=2,
    ):
        arrival = finite_number(run["arrival_rate_rps"], "arrival_rate_rps")
        summary = run["summary"]
        if not isinstance(summary, dict) or set(summary) != CURVE_SUMMARY_FIELDS:
            raise ValueError("Curve summary must match the serving command output")
        limits = _validate_slo(summary["slo"])
        if curve_slo is None:
            curve_slo = limits
        elif limits != curve_slo:
            raise ValueError("All curve points must use the same SLO")
        nonnegative_integer(summary["request_count"], "request_count", positive=True)
        for field in ("successful_requests", "failed_or_timeout_requests"):
            nonnegative_integer(summary[field], field)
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
        excluded = nonnegative_integer(
            summary["tpot_excluded_single_token_requests"],
            "tpot_excluded_single_token_requests",
        )
        if summary["tpot_ms"]["count"] + excluded != summary["successful_requests"]:
            raise ValueError(
                "tpot count plus exclusions must equal successful_requests"
            )
        goodput = finite_number(
            summary["goodput_requests_per_second"], "goodput", allow_zero=True
        )
        if goodput > summary["successful_requests"] / window:
            raise ValueError("goodput cannot exceed successful requests per second")
        output_tokens = nonnegative_integer(summary["output_tokens"], "output_tokens")
        output_throughput = finite_number(
            summary["output_tokens_per_second"], "output throughput", allow_zero=True
        )
        if output_throughput != output_tokens / window:
            raise ValueError("output throughput does not match tokens and window")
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
                "latency_p99_ms": summary["latency_ms"]["p99"],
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
