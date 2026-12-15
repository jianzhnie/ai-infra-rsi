"""Pipeline analysis reports bounds rather than invented bubble attribution."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.performance.training import summarize_pipeline


def test_summary_computes_lower_bound_and_stage_imbalance() -> None:
    result = summarize_pipeline(
        {"micro_batches": 4, "stage_times_ms": [10, 20, 15], "measured_update_ms": 100}
    )
    assert result["critical_path_lower_bound_ms"] == 80
    assert result["non_compute_overhead_ms"] == 20
    assert result["non_compute_overhead_ratio"] == 0.2
    assert result["stage_max_over_mean"] == 20 / 15
    assert "not_exact_bubble" in result["accounting"]


def test_impossible_update_time_is_rejected() -> None:
    with pytest.raises(ValueError, match="below the critical-path"):
        summarize_pipeline(
            {"micro_batches": 4, "stage_times_ms": [10, 20], "measured_update_ms": 70}
        )


def test_pipeline_cli_executes_from_repository_root(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "pipeline.json"
    path.write_text(
        json.dumps(
            {"micro_batches": 4, "stage_times_ms": [10, 20], "measured_update_ms": 90}
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/analyze_performance.py"),
            "pipeline-schedule",
            str(path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["non_compute_overhead_ms"] == 10
