"""RL iteration summaries retain full boundaries, overlap, and sample freshness."""

import pytest

from scripts.analyze_rl_iteration import summarize_iterations


def iteration():
    return {
        "iteration_id": "synthetic-001",
        "policy_version": 7,
        "start_ms": 0,
        "end_ms": 120,
        "generated_samples": 20,
        "accepted_samples": 16,
        "stale_samples": 2,
        "phases": {
            "rollout": {"start_ms": 10, "end_ms": 60},
            "reward": {"start_ms": 50, "end_ms": 70},
            "logprob": {"start_ms": 70, "end_ms": 80},
            "update": {"start_ms": 80, "end_ms": 110},
            "weight_sync": {"start_ms": 110, "end_ms": 115},
        },
    }


def test_summary_uses_full_iteration_and_interval_union() -> None:
    result = summarize_iterations([iteration()])["iterations"][0]
    assert result["iteration_wall_ms"] == 120
    assert result["occupied_union_ms"] == 105
    assert result["idle_ms"] == 15
    assert result["accepted_samples_per_second"] == pytest.approx(16000 / 120)
    assert result["stale_sample_ratio"] == 0.1


def test_zero_accepted_samples_is_valid() -> None:
    record = iteration()
    record["accepted_samples"] = 0
    result = summarize_iterations([record])["iterations"][0]
    assert result["accepted_samples_per_second"] == 0


def test_sample_accounting_cannot_exceed_generated() -> None:
    record = iteration()
    record["stale_samples"] = 10
    with pytest.raises(ValueError, match="cannot exceed"):
        summarize_iterations([record])


def test_all_critical_path_phases_are_required() -> None:
    record = iteration()
    del record["phases"]["weight_sync"]
    with pytest.raises(ValueError, match="five documented phases"):
        summarize_iterations([record])


def test_phase_cannot_move_work_outside_iteration_boundary() -> None:
    record = iteration()
    record["phases"]["update"]["end_ms"] = 130
    with pytest.raises(ValueError, match="within the iteration"):
        summarize_iterations([record])


def test_zero_generated_samples_has_unknown_stale_ratio() -> None:
    record = iteration()
    record.update(generated_samples=0, accepted_samples=0, stale_samples=0)
    result = summarize_iterations([record])["iterations"][0]
    assert result["stale_sample_ratio"] is None
