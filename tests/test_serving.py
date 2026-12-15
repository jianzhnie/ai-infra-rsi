"""Serving summaries use raw requests and preserve failure/SLO semantics."""

import pytest

from autoresearch.performance.serving import summarize_requests


def slo():
    return {"max_ttft_ms": 50, "max_tpot_ms": 20, "max_latency_ms": 200}


def test_summary_computes_raw_request_percentiles_and_goodput() -> None:
    requests = [
        {
            "request_id": "a",
            "status": "success",
            "ttft_ms": 20,
            "latency_ms": 100,
            "output_tokens": 5,
        },
        {
            "request_id": "b",
            "status": "success",
            "ttft_ms": 80,
            "latency_ms": 180,
            "output_tokens": 3,
        },
        {
            "request_id": "c",
            "status": "success",
            "ttft_ms": 10,
            "latency_ms": 10,
            "output_tokens": 1,
        },
        {
            "request_id": "d",
            "status": "timeout",
            "ttft_ms": None,
            "latency_ms": None,
            "output_tokens": None,
        },
    ]
    result = summarize_requests(requests, 2, slo())
    assert result["request_count"] == 4
    assert result["failed_or_timeout_requests"] == 1
    assert result["goodput_requests_per_second"] == 0.5
    assert result["output_tokens_per_second"] == 4.5
    assert result["tpot_ms"]["count"] == 2
    assert result["tpot_ms"]["p50"] == 35
    assert result["tpot_excluded_single_token_requests"] == 1


def test_zero_goodput_is_valid() -> None:
    requests = [
        {
            "request_id": "a",
            "status": "success",
            "ttft_ms": 100,
            "latency_ms": 300,
            "output_tokens": 2,
        }
    ]
    result = summarize_requests(requests, 1, slo())
    assert result["goodput_requests_per_second"] == 0


def test_failed_requests_require_null_measurements() -> None:
    requests = [
        {
            "request_id": "a",
            "status": "failed",
            "ttft_ms": 0,
            "latency_ms": None,
            "output_tokens": None,
        }
    ]
    with pytest.raises(ValueError, match="null measurements"):
        summarize_requests(requests, 1, slo())


def test_tpot_is_undefined_for_single_token_output() -> None:
    requests = [
        {
            "request_id": "a",
            "status": "success",
            "ttft_ms": 10,
            "latency_ms": 10,
            "output_tokens": 1,
        }
    ]
    limits = slo()
    limits["max_tpot_ms"] = 1
    result = summarize_requests(requests, 1, limits)
    assert result["goodput_requests_per_second"] == 0
    assert result["tpot_ms"]["p99"] is None


def test_invalid_ttft_and_duplicate_ids_are_rejected() -> None:
    request = {
        "request_id": "a",
        "status": "success",
        "ttft_ms": 20,
        "latency_ms": 10,
        "output_tokens": 2,
    }
    with pytest.raises(ValueError, match="cannot exceed"):
        summarize_requests([request], 1, slo())
    request["latency_ms"] = 100
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_requests([request, request], 1, slo())
