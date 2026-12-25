"""Kernel fusion requires numerics and latency, not just fewer launches."""

import json
import subprocess
import sys
from pathlib import Path

from autoresearch.performance.kernels import summarize_fusion


def record():
    return {
        "workload_key": "tokens=128,dtype=bf16",
        "baseline_ms": 10,
        "fused_ms": 6,
        "baseline_bytes": 1000,
        "fused_bytes": 600,
        "baseline_launches": 5,
        "fused_launches": 2,
        "forward_status": "passed",
        "backward_status": "passed",
    }


def test_fusion_reports_traffic_launches_and_speedup() -> None:
    result = summarize_fusion([record()])["records"][0]
    assert result["speedup"] == 10 / 6
    assert result["bytes_saved"] == 400
    assert result["bytes_saved_ratio"] == 0.4
    assert result["launches_removed"] == 3
    assert result["decision"] == "accepted"


def test_backward_failure_or_latency_regression_is_rejected() -> None:
    invalid = record()
    invalid["backward_status"] = "failed"
    assert summarize_fusion([invalid])["records"][0]["decision"] == "rejected"
    slower = record()
    slower["fused_ms"] = 12
    assert summarize_fusion([slower])["records"][0]["decision"] == "rejected"


def test_missing_backward_evidence_is_inconclusive() -> None:
    unknown = record()
    unknown["backward_status"] = "not_run"
    assert summarize_fusion([unknown])["records"][0]["decision"] == "inconclusive"


def test_fusion_cli_executes_from_repository_root(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "fusion.json"
    path.write_text(json.dumps([record()]))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoresearch.performance",
            "kernel-fusion",
            str(path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["records"][0]["bytes_saved"] == 400


def test_fusion_regression_overrides_missing_evidence() -> None:
    case = record()
    case.update(fused_ms=12, backward_status="not_run")
    assert summarize_fusion([case])["records"][0]["decision"] == "rejected"


def test_only_explicit_inference_can_skip_backward():
    rows = [record() | {"backward_status": "not_applicable"}]
    assert summarize_fusion(rows)["records"][0]["decision"] == "inconclusive"
    for mode, expected in [("training", "rejected"), ("inference", "accepted")]:
        result = summarize_fusion({"mode": mode, "records": rows})
        assert result["records"][0]["decision"] == expected
