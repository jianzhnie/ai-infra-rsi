"""RL rollout comparisons include total device cost and sample freshness."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.performance.rl import summarize_rollout


def record():
    return {
        "workload_key": "synthetic-rollout",
        "policy_version": 3,
        "actor_devices": 2,
        "rollout_devices": 2,
        "wall_seconds": 60,
        "generated_samples": 120,
        "accepted_samples": 100,
        "stale_samples": 10,
        "reward_semantics_hash": "synthetic-reward",
    }


def test_summary_computes_accepted_samples_per_device_hour() -> None:
    result = summarize_rollout([record()])["records"][0]
    assert result["total_devices"] == 4
    assert result["accepted_samples_per_second"] == 100 / 60
    assert result["accepted_samples_per_device_hour"] == 1500
    assert result["stale_sample_ratio"] == 10 / 120
    assert "not_complete_iteration" in result["scope"]


def test_zero_accepted_samples_is_valid() -> None:
    zero = record()
    zero["accepted_samples"] = 0
    assert (
        summarize_rollout([zero])["records"][0]["accepted_samples_per_device_hour"] == 0
    )


def test_sample_conservation_is_required() -> None:
    invalid = record()
    invalid["stale_samples"] = 30
    with pytest.raises(ValueError, match="cannot exceed"):
        summarize_rollout([invalid])


def test_rollout_cli_executes_from_repository_root(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "rollout.json"
    path.write_text(json.dumps([record()]))
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/analyze_performance.py"),
            "rl-rollout",
            str(path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert (
        json.loads(result.stdout)["records"][0]["accepted_samples_per_device_hour"]
        == 1500
    )
