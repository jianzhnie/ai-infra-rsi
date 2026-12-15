"""Compare measured serving load points without fitting a capacity model."""

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from autoresearch.performance.numbers import finite_number
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autoresearch.performance.numbers import finite_number

SUMMARY_FIELDS = {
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
        if not isinstance(summary, dict) or set(summary) != SUMMARY_FIELDS:
            raise ValueError("Curve summary must be analyze_serving.py output")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curve", type=Path, help="JSON array of measured load points")
    args = parser.parse_args()
    try:
        result = summarize_curve(json.loads(args.curve.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid serving curve: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
