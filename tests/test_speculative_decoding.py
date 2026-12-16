"""Speculative decoding requires full-cost improvement and output evidence."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.performance.serving import summarize_speculative


def record():
    return {
        "workload_key": "batch=4,input=128,output=32",
        "baseline_ms": 100,
        "speculative_ms": 80,
        "drafted_tokens": 20,
        "accepted_draft_tokens": 15,
        "target_forward_calls": 5,
        "outputs_match": True,
    }


def test_summary_combines_acceptance_and_full_cost() -> None:
    result = summarize_speculative([record()])["records"][0]
    assert result["draft_acceptance_rate"] == 0.75
    assert result["accepted_draft_tokens_per_target_call"] == 3
    assert result["end_to_end_speedup"] == 1.25
    assert result["decision"] == "accepted"


def test_zero_acceptance_and_slower_speculation_are_rejected() -> None:
    slower = record()
    slower["accepted_draft_tokens"] = 0
    slower["speculative_ms"] = 110
    result = summarize_speculative([slower])["records"][0]
    assert result["draft_acceptance_rate"] == 0
    assert result["decision"] == "rejected"


def test_output_mismatch_or_unknown_cannot_pass() -> None:
    mismatch = record()
    mismatch["outputs_match"] = False
    assert summarize_speculative([mismatch])["records"][0]["decision"] == "rejected"
    unknown = record()
    unknown["outputs_match"] = None
    assert summarize_speculative([unknown])["records"][0]["decision"] == "inconclusive"


def test_accepted_tokens_cannot_exceed_drafted() -> None:
    invalid = record()
    invalid["accepted_draft_tokens"] = 21
    with pytest.raises(ValueError, match="between zero"):
        summarize_speculative([invalid])


def test_speculative_cli_executes_from_repository_root(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "speculative.json"
    path.write_text(json.dumps([record()]))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoresearch.performance",
            "speculative-decoding",
            str(path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["records"][0]["end_to_end_speedup"] == 1.25


@pytest.mark.parametrize("invalid", [0, 1, 1.0])
def test_output_evidence_rejects_numeric_flags(invalid):
    sample = record()
    sample["outputs_match"] = invalid
    with pytest.raises(ValueError, match="outputs_match"):
        summarize_speculative([sample])
