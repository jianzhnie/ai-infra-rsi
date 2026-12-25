"""Check request summaries before ranking measured serving load points."""

import math

from autoresearch.common.validation import (
    finite_number,
    nonnegative_integer,
    unique_records,
)

from .requests import validate_slo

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


def _validate_observations(summary: dict) -> int:
    nonnegative_integer(summary["request_count"], "request_count", positive=True)
    for field in ("successful_requests", "failed_or_timeout_requests"):
        nonnegative_integer(summary[field], field)
    if (
        summary["successful_requests"] + summary["failed_or_timeout_requests"]
        != summary["request_count"]
    ):
        raise ValueError("Request outcomes do not conserve request_count")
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
        raise ValueError("tpot count plus exclusions must equal successful_requests")
    if summary["successful_requests"] and any(
        summary["ttft_ms"][q] > summary["latency_ms"][q] for q in ("p50", "p95", "p99")
    ):
        raise ValueError("TTFT percentiles cannot exceed end-to-end latency")

    return excluded


def _validate_rates(summary: dict, limits: dict, excluded: int) -> tuple[float, float]:
    window = finite_number(summary["window_seconds"], "window_seconds")
    goodput = finite_number(
        summary["goodput_requests_per_second"], "goodput", allow_zero=True
    )
    eligible = summary["successful_requests"]
    if limits["max_tpot_ms"] is not None:
        eligible -= excluded
    if goodput > eligible / window:
        raise ValueError(
            "goodput cannot exceed eligible successful requests per second"
        )
    # Reconstruct the integer numerator, then repeat the original division.
    # Multiplication alone may give 28.999999999999996 for 29 / 100.
    passed = round(finite_number(goodput * window, "goodput count", allow_zero=True))
    if passed / window != goodput:
        raise ValueError("goodput must represent a whole number of requests")
    if all(limit is None for limit in limits.values()) and goodput != eligible / window:
        raise ValueError("goodput must count all successes without SLO limits")
    if summary["successful_requests"] and summary["latency_ms"]["p99"] > window * 1000:
        raise ValueError("Latency percentile exceeds the drained window")
    # Every passing request satisfies each active limit. Both order statistics
    # of an interpolated percentile must be in that prefix to prove a conflict.
    for field in ("ttft_ms", "tpot_ms", "latency_ms"):
        limit = limits["max_" + field]
        if limit is None or not passed:
            continue
        values = summary[field]
        for q in (50, 95, 99):
            upper = math.ceil((values["count"] - 1) * (q / 100))
            if upper < passed and values[f"p{q}"] > math.nextafter(limit, math.inf):
                raise ValueError(f"{field} percentile contradicts SLO goodput")
    output_tokens = nonnegative_integer(summary["output_tokens"], "output_tokens")
    multi = summary["tpot_ms"]["count"]
    if output_tokens < excluded + 2 * multi or (
        not multi and output_tokens != excluded
    ):
        raise ValueError(
            "output_tokens inconsistent with single and multi-token counts"
        )
    output_throughput = finite_number(
        summary["output_tokens_per_second"], "output throughput", allow_zero=True
    )
    if output_throughput != output_tokens / window:
        raise ValueError("output throughput does not match tokens and window")
    return goodput, output_throughput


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
        limits = validate_slo(summary["slo"])
        if curve_slo is None:
            curve_slo = limits
        elif limits != curve_slo:
            raise ValueError("All curve points must use the same SLO")
        excluded = _validate_observations(summary)
        goodput, output_throughput = _validate_rates(summary, limits, excluded)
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
