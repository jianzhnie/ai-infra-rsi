"""Summarize existing serving request records without contacting a service."""

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from autoresearch.performance.numbers import finite_number
    from autoresearch.performance.percentiles import linear_percentile
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autoresearch.performance.numbers import finite_number
    from autoresearch.performance.percentiles import linear_percentile

REQUEST_FIELDS = {"request_id", "status", "ttft_ms", "latency_ms", "output_tokens"}
SLO_FIELDS = {"max_ttft_ms", "max_tpot_ms", "max_latency_ms"}


def _latency_summary(values: list[float]) -> dict:
    return {
        "count": len(values),
        "p50": linear_percentile(values, 0.50),
        "p95": linear_percentile(values, 0.95),
        "p99": linear_percentile(values, 0.99),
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path, help="JSON array of request records")
    parser.add_argument("--window-seconds", type=float, required=True)
    parser.add_argument("--slo", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = summarize_requests(
            json.loads(args.requests.read_text()),
            args.window_seconds,
            json.loads(args.slo.read_text()),
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid serving records: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
