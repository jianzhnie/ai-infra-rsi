"""Graph replay comparisons require output evidence and preserve capture costs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.performance.kernels import summarize_graph


def record():
    return {
        "shape_key": "batch=4,seq=128",
        "eager_ms": 10,
        "replay_ms": 5,
        "capture_ms": 100,
        "fallback_count": 1,
        "peak_eager_bytes": 1000,
        "peak_graph_bytes": 1400,
        "outputs_match": True,
    }


def test_matching_faster_replay_is_shape_local_accepted() -> None:
    result = summarize_graph([record()])["records"][0]
    assert result["replay_speedup"] == 2
    assert result["capture_ms"] == 100
    assert result["peak_memory_delta_bytes"] == 400
    assert result["fallback_count"] == 1
    assert result["decision"] == "accepted"


def test_output_mismatch_or_slower_replay_is_rejected() -> None:
    mismatch = record()
    mismatch["outputs_match"] = False
    assert summarize_graph([mismatch])["records"][0]["decision"] == "rejected"
    slower = record()
    slower["replay_ms"] = 12
    assert summarize_graph([slower])["records"][0]["decision"] == "rejected"


def test_missing_output_evidence_is_inconclusive() -> None:
    unknown = record()
    unknown["outputs_match"] = None
    assert summarize_graph([unknown])["records"][0]["decision"] == "inconclusive"


def test_graph_cli_executes_from_repository_root(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "graph.json"
    path.write_text(json.dumps([record()]))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoresearch.performance",
            "graph-execution",
            str(path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["records"][0]["replay_speedup"] == 2


@pytest.mark.parametrize("invalid", [0, 1, 1.0])
def test_output_evidence_rejects_numeric_flags(invalid):
    sample = record()
    sample["outputs_match"] = invalid
    with pytest.raises(ValueError, match="outputs_match"):
        summarize_graph([sample])


def test_graph_missing_output_check_remains_inconclusive_even_if_slower() -> None:
    case = record()
    case.update(replay_ms=12, outputs_match=None)
    assert summarize_graph([case])["records"][0]["decision"] == "inconclusive"


@pytest.mark.parametrize("case", ["duplicate", "overflow"])
def test_graph_cli_rejects_ambiguous_or_nonfinite_results(tmp_path, case):
    sample = record()
    if case == "overflow":
        sample.update(eager_ms=1e308, replay_ms=1e-308)
    payload = json.dumps([sample])
    if case == "duplicate":
        payload = payload.replace(
            '"outputs_match": true', '"outputs_match": false, "outputs_match": true'
        )
    path = tmp_path / "graph.json"
    path.write_text(payload)
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "autoresearch.performance",
            "graph-execution",
            str(path),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert not result.stdout
    assert "Traceback" not in result.stderr
    assert ("outputs_match" if case == "duplicate" else "JSON") in result.stderr


@pytest.mark.parametrize(
    "replay,capture,expected",
    [(0.2, 0.3, 3), (0.2, 0.31, 4), (0.3, 1, None), (0.2, 0, 0)],
)
def test_graph_break_even_counts_only_successful_replays(replay, capture, expected):
    row = record() | {"eager_ms": 0.3, "replay_ms": replay, "capture_ms": capture}
    assert summarize_graph([row])["records"][0]["break_even_replays"] == expected
