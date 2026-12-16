"""KV cache summaries preserve prefix, block, and unknown correctness semantics."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.performance.serving import summarize_kv_cache


def records():
    return {
        "block_size": 16,
        "requests": [
            {
                "request_id": "a",
                "prefix_tokens": 32,
                "cached_prefix_tokens": 16,
                "sequence_tokens": 40,
                "allocated_blocks": 3,
            },
            {
                "request_id": "b",
                "prefix_tokens": 0,
                "cached_prefix_tokens": 0,
                "sequence_tokens": 8,
                "allocated_blocks": 1,
            },
        ],
    }


def test_summary_computes_prefix_hits_and_block_utilization() -> None:
    result = summarize_kv_cache(records())
    assert result["prefix_hit_ratio"] == 0.5
    assert result["allocated_tokens"] == 64
    assert result["unused_allocated_tokens"] == 16
    assert result["block_utilization"] == 0.75
    assert result["cache_correctness"] == "not_verified_by_statistics"


def test_zero_total_prefix_has_unknown_hit_ratio() -> None:
    record = records()
    record["requests"] = [record["requests"][1]]
    assert summarize_kv_cache(record)["prefix_hit_ratio"] is None


def test_cached_prefix_and_capacity_are_validated() -> None:
    record = records()
    record["requests"][0]["cached_prefix_tokens"] = 33
    with pytest.raises(ValueError, match="cannot exceed"):
        summarize_kv_cache(record)
    record = records()
    record["requests"][0]["allocated_blocks"] = 2
    with pytest.raises(ValueError, match="cannot hold"):
        summarize_kv_cache(record)


def test_kv_cli_executes_from_repository_root(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "kv.json"
    path.write_text(json.dumps(records()))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoresearch.performance",
            "kv-cache",
            str(path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["block_utilization"] == 0.75


def test_block_capacity_uses_exact_integer_arithmetic():
    record = records()
    record["requests"][0].update(sequence_tokens=2**53 + 1, allocated_blocks=2**49)
    with pytest.raises(ValueError, match="cannot hold"):
        summarize_kv_cache(record)
