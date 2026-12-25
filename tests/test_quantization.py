"""Precision candidates cannot bypass quality or real backend verification."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.performance.kernels import summarize_quantization


def record():
    return {
        "workload_key": "synthetic-eval",
        "dtype": "bf16",
        "baseline_ms": 100,
        "candidate_ms": 80,
        "baseline_quality": 0.9,
        "candidate_quality": 0.89,
        "quality_threshold": 0.88,
        "quality_direction": "maximize",
        "backend_verified": True,
        "actual_kernel_path": "synthetic_low_precision_kernel",
        "peak_baseline_bytes": 2000,
        "peak_candidate_bytes": 1500,
    }


def test_quality_speed_and_memory_are_reported_together() -> None:
    result = summarize_quantization([record()])["records"][0]
    assert result["speedup"] == 1.25
    assert result["quality_delta"] == pytest.approx(-0.01)
    assert result["quality_gate_passed"]
    assert result["peak_memory_delta_bytes"] == -500
    assert result["decision"] == "accepted"


def test_quality_regression_or_unverified_backend_is_rejected() -> None:
    low_quality = record()
    low_quality["candidate_quality"] = 0.8
    assert summarize_quantization([low_quality])["records"][0]["decision"] == "rejected"
    fallback = record()
    fallback["backend_verified"] = False
    assert summarize_quantization([fallback])["records"][0]["decision"] == "rejected"


def test_missing_quality_evidence_is_inconclusive() -> None:
    unknown = record()
    unknown["baseline_quality"] = None
    unknown["candidate_quality"] = None
    result = summarize_quantization([unknown])["records"][0]
    assert result["quality_gate_passed"] is None
    assert result["decision"] == "inconclusive"


def test_quantization_cli_executes_from_repository_root(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "quantization.json"
    path.write_text(json.dumps([record()]))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoresearch.performance",
            "quantization",
            str(path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["records"][0]["speedup"] == 1.25


@pytest.mark.parametrize(
    "direction,baseline,candidate", [("maximize", -2, -1), ("minimize", 0, -1)]
)
def test_strong_candidate_cannot_hide_a_failing_quality_reference(
    direction, baseline, candidate
):
    case = record() | {
        "quality_direction": direction,
        "quality_threshold": -1,
        "baseline_quality": baseline,
        "candidate_quality": candidate,
    }
    result = summarize_quantization([case])["records"][0]
    assert result["decision"] == "rejected"
    assert result["baseline_quality_gate_passed"] is False
    assert result["quality_gate_passed"] is True
    case.update(baseline_quality=None)
    assert summarize_quantization([case])["records"][0]["decision"] == "inconclusive"


def test_peak_deltas_preserve_integer_bytes():
    case = record() | {"peak_baseline_bytes": 2**53, "peak_candidate_bytes": 2**53 + 1}
    assert summarize_quantization([case])["records"][0]["peak_memory_delta_bytes"] == 1
    with pytest.raises(ValueError, match="integer"):
        summarize_quantization([case | {"peak_candidate_bytes": 0.5}])
