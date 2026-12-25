"""Serving curves select only measured SLO-goodput points."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.performance.serving import summarize_curve, summarize_requests

SLO = {"max_ttft_ms": 50, "max_tpot_ms": 100, "max_latency_ms": 200}


def summary(ttft_ms: int) -> dict:
    return summarize_requests(
        [
            {
                "request_id": "a",
                "status": "success",
                "ttft_ms": ttft_ms,
                "latency_ms": 100,
                "output_tokens": 2,
            }
        ],
        1,
        SLO,
    )


def test_curve_selects_best_observed_goodput() -> None:
    result = summarize_curve(
        [
            {"label": "low", "arrival_rate_rps": 1, "summary": summary(10)},
            {"label": "high", "arrival_rate_rps": 4, "summary": summary(80)},
            {"label": "mid", "arrival_rate_rps": 2, "summary": summary(20)},
        ]
    )
    assert result["best_observed_label"] == "mid"
    assert result["best_observed_goodput_requests_per_second"] == 1
    assert [point["label"] for point in result["points"]] == ["low", "mid", "high"]
    assert result["points"][-1]["goodput_over_arrival"] == 0


def test_curve_preserves_completely_failed_point() -> None:
    failed = summarize_requests(
        [
            {
                "request_id": "a",
                "status": "timeout",
                "ttft_ms": None,
                "latency_ms": None,
                "output_tokens": None,
            }
        ],
        1,
        SLO,
    )
    result = summarize_curve(
        [
            {"label": "failed", "arrival_rate_rps": 2, "summary": failed},
            {"label": "healthy", "arrival_rate_rps": 1, "summary": summary(10)},
        ]
    )
    assert result["points"][1]["latency_p99_ms"] is None
    assert result["points"][1]["failed_or_timeout_ratio"] == 1
    assert result["best_observed_label"] == "healthy"


def test_curve_requires_distinct_measured_points() -> None:
    point = {"label": "same", "arrival_rate_rps": 1, "summary": summary(10)}
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_curve([point, point])


def test_curve_cli_executes_from_repository_root(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "curve.json"
    path.write_text(
        json.dumps(
            [
                {"label": "low", "arrival_rate_rps": 1, "summary": summary(10)},
                {"label": "high", "arrival_rate_rps": 2, "summary": summary(20)},
            ]
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoresearch.performance",
            "serving-curve",
            str(path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["best_observed_label"] == "high"


def test_curve_rejects_physically_impossible_goodput() -> None:
    impossible = summary(10)
    impossible["goodput_requests_per_second"] = 2
    with pytest.raises(ValueError, match="cannot exceed"):
        summarize_curve(
            [
                {"label": "bad", "arrival_rate_rps": 1, "summary": impossible},
                {"label": "ok", "arrival_rate_rps": 2, "summary": summary(10)},
            ]
        )


def test_curve_rejects_malformed_nested_latency_summary() -> None:
    malformed = summary(10)
    del malformed["latency_ms"]["p99"]
    with pytest.raises(ValueError, match="p50, p95 and p99"):
        summarize_curve(
            [
                {"label": "bad", "arrival_rate_rps": 1, "summary": malformed},
                {"label": "ok", "arrival_rate_rps": 2, "summary": summary(10)},
            ]
        )


@pytest.mark.parametrize("case", ["mixed_slo", "excluded_count", "empty_percentiles"])
def test_curve_requires_comparable_summaries(case):
    bad = summary(10)
    if case == "mixed_slo":
        bad["slo"]["max_ttft_ms"] = 999
    elif case == "excluded_count":
        bad["tpot_excluded_single_token_requests"] = 1
    else:
        bad["tpot_ms"]["count"] = 0
        bad["tpot_excluded_single_token_requests"] = 1
    with pytest.raises(ValueError, match="SLO|tpot"):
        summarize_curve(
            [
                {"label": "ok", "arrival_rate_rps": 1, "summary": summary(10)},
                {"label": "bad", "arrival_rate_rps": 2, "summary": bad},
            ]
        )


@pytest.mark.parametrize(
    "fault", ["single_token", "fractional_request", "missing_tokens", "ttft_after_end"]
)
def test_curve_rejects_impossible_request_totals(fault):
    bad = summary(10)
    if fault == "single_token":
        bad["tpot_excluded_single_token_requests"] = 1
        bad["tpot_ms"] = {"count": 0, "p50": None, "p95": None, "p99": None}
        bad.update(output_tokens=1, output_tokens_per_second=1)
    elif fault == "fractional_request":
        bad["goodput_requests_per_second"] = 0.5
    elif fault == "missing_tokens":
        bad.update(output_tokens=1, output_tokens_per_second=1)
    else:
        bad["ttft_ms"].update(p50=110, p95=110, p99=110)
    with pytest.raises(ValueError, match="goodput|token|TTFT"):
        summarize_curve(
            [
                {"label": "ok", "arrival_rate_rps": 1, "summary": summary(10)},
                {"label": "bad", "arrival_rate_rps": 2, "summary": bad},
            ]
        )


def test_curve_accepts_goodput_with_inexact_float_product():
    requests = [
        {
            "request_id": str(i),
            "status": "success",
            "ttft_ms": 10,
            "latency_ms": 100,
            "output_tokens": 2,
        }
        for i in range(29)
    ]
    result = summarize_curve(
        [
            {
                "label": "low",
                "arrival_rate_rps": 1,
                "summary": summarize_requests(requests, 100, SLO),
            },
            {"label": "high", "arrival_rate_rps": 2, "summary": summary(80)},
        ]
    )
    assert result["best_observed_goodput_requests_per_second"] == 0.29


def test_curve_cannot_claim_every_success_passed_with_a_tail_over_slo():
    bad = summary(80)
    bad["goodput_requests_per_second"] = 1
    with pytest.raises(ValueError, match="SLO"):
        summarize_curve(
            [
                {"label": "high", "arrival_rate_rps": 2, "summary": bad},
                {"label": "low", "arrival_rate_rps": 1, "summary": summary(10)},
            ]
        )
