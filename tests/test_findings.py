"""Backend-neutral findings preserve timing gaps and reject unknown schemas."""

import pytest

from autoresearch.performance.findings import (
    analyze_collective_intervals,
    validate_findings,
)


def finding():
    return {
        "version": 1,
        "findings": [
            {
                "phase": "dispatch",
                "rank": 3,
                "shape": "tokens=128,experts=8",
                "duration_us": 20,
                "critical_path": True,
                "source_artifact": "synthetic.json",
                "confidence": "low",
                "hypothesis": "rank arrival skew; not yet confirmed",
                "next_skill": "profile-collective-communication",
            }
        ],
    }


def test_findings_round_trip_is_deterministic() -> None:
    report = finding()
    assert validate_findings(report) is report


@pytest.mark.parametrize("field", ["phase", "source_artifact", "hypothesis"])
def test_findings_reject_missing_evidence(field: str) -> None:
    report = finding()
    report["findings"][0][field] = ""
    with pytest.raises(ValueError, match=field):
        validate_findings(report)


def test_findings_reject_unknown_schema_and_invalid_duration() -> None:
    report = finding()
    report["findings"][0]["unexpected"] = "not allowed"
    with pytest.raises(ValueError, match="invalid fields"):
        validate_findings(report)
    report = finding()
    report["findings"][0]["duration_us"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_findings(report)


def test_collective_analysis_separates_arrival_skew_from_overlap() -> None:
    result = analyze_collective_intervals(
        [
            {"collective": "alltoall", "rank": 0, "start_us": 0, "duration_us": 10},
            {"collective": "alltoall", "rank": 1, "start_us": 8, "duration_us": 10},
            {"collective": "alltoall", "rank": 2, "start_us": 30, "duration_us": 5},
        ]
    )
    assert result["arrival_skew_us"] == 30
    assert result["occupied_union_us"] == 23
    assert result["fully_overlapped_us"] == 0
    assert result["slowest_arrival_rank"] == 2
    assert result["earliest_finish_rank"] == 0


def test_collective_analysis_requires_complete_consistent_events() -> None:
    with pytest.raises(ValueError, match="at least two"):
        analyze_collective_intervals([])
    events = [
        {"collective": "allreduce", "rank": 0, "start_us": 0, "duration_us": 10},
        {"collective": "allreduce", "rank": 0, "start_us": 1, "duration_us": 10},
    ]
    with pytest.raises(ValueError, match="exactly one event"):
        analyze_collective_intervals(events)
    events[1]["rank"] = 1
    del events[1]["start_us"]
    with pytest.raises(ValueError, match="unknown fields"):
        analyze_collective_intervals(events)


def test_aligned_rank_times_never_fill_missing_samples():
    from autoresearch.performance.findings import aligned_rank_times

    assert aligned_rank_times({1: 20, 0: 20, 2: 15}, 3) == {
        "wall_us": 20,
        "slowest_ranks": [0, 1],
        "rank_spread_us": 5,
    }
    for times in ({0: 20}, {0: 20, 2: 15}, {0: 20, 1: None}, {0: True, 1: 15}):
        with pytest.raises(ValueError):
            aligned_rank_times(times, 2)
