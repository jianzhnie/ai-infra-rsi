"""Capacity planning selects only measured feasible points and explicit costs."""

import json
import subprocess
import sys
from pathlib import Path

from autoresearch.performance.serving import select_capacity


def record():
    return {
        "target_goodput_rps": 10,
        "points": [
            {
                "label": "small",
                "device_count": 1,
                "cost_per_device_hour": 2,
                "goodput_requests_per_second": 5,
                "output_tokens_per_second": 500,
            },
            {
                "label": "medium",
                "device_count": 2,
                "cost_per_device_hour": 2,
                "goodput_requests_per_second": 12,
                "output_tokens_per_second": 1200,
            },
            {
                "label": "large",
                "device_count": 4,
                "cost_per_device_hour": 2,
                "goodput_requests_per_second": 20,
                "output_tokens_per_second": 2000,
            },
        ],
    }


def test_selects_lowest_cost_measured_feasible_point() -> None:
    result = select_capacity(record())
    assert result["selected_label"] == "medium"
    assert result["status"] == "selected"
    medium = result["points"][1]
    assert medium["goodput_per_device"] == 6
    assert medium["cost_per_million_output_tokens"] == 4_000_000 / 4_320_000
    assert "not_capacity_extrapolation" in result["selection"]


def test_no_feasible_measured_point_is_explicit() -> None:
    value = record()
    value["target_goodput_rps"] = 100
    result = select_capacity(value)
    assert result["selected_label"] is None
    assert result["status"] == "no_measured_point_meets_target"


def test_capacity_cli_executes_from_repository_root(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "capacity.json"
    path.write_text(json.dumps(record()))
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/analyze_performance.py"),
            "serving-capacity",
            str(path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["selected_label"] == "medium"
