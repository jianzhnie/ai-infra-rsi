"""CP load statistics preserve query conservation and unknown mask correctness."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.performance.training import summarize_context_parallel


def record():
    return {
        "sequence_tokens": 100,
        "cp_size": 2,
        "ranks": [
            {"rank": 0, "query_tokens": 50, "key_tokens": 50, "causal_work_units": 100},
            {
                "rank": 1,
                "query_tokens": 50,
                "key_tokens": 100,
                "causal_work_units": 300,
            },
        ],
    }


def test_summary_computes_causal_work_skew() -> None:
    result = summarize_context_parallel(record())
    assert result["total_causal_work_units"] == 400
    assert result["work_max_over_mean"] == 1.5
    assert result["work_coefficient_of_variation"] == 0.5
    assert result["mask_position_correctness"] == "not_verified_by_statistics"


def test_query_conservation_and_rank_completeness_are_required() -> None:
    invalid = record()
    invalid["ranks"][0]["query_tokens"] = 40
    with pytest.raises(ValueError, match="must sum"):
        summarize_context_parallel(invalid)
    invalid = record()
    invalid["ranks"][1]["rank"] = 2
    with pytest.raises(ValueError, match="numbered"):
        summarize_context_parallel(invalid)


def test_cp_cli_executes_from_repository_root(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "cp.json"
    path.write_text(json.dumps(record()))
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/analyze_performance.py"),
            "context-parallel",
            str(path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["work_max_over_mean"] == 1.5
