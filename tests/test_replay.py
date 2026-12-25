"""Check candidate ordering, cost accounting and caller verification."""

import copy
import json
import subprocess
import sys

import pytest
from workflow_samples import (
    kernel_case_replay,
    kernel_replay,
    raw_caller,
    replay_spec,
    rl_replay,
    serving_windows,
)

from autoresearch.workflow.replay import recommend, replay


def test_budget_replay_includes_failures_and_exact_limits():
    spec = replay_spec()
    result = replay(spec)
    assert result["grid"]["confirmed"] == ["b"]
    assert result["grid"]["device_hours"] == pytest.approx(1 / 30)
    spec["budget"]["max_wall_seconds"] = 119
    result = replay(spec)
    assert not result["grid"]["confirmed"]
    assert result["priority"]["confirmed"] == ["b"]


@pytest.mark.parametrize(
    ("status", "decision"), [("failed", "rejected"), ("unknown", "inconclusive")]
)
def test_replay_semantic_gate_dominates_improvement(status, decision):
    spec = replay_spec()
    spec["trials"][1]["evidence"]["checks"]["grad"] = status
    result = replay(spec)
    assert result["trials"]["b"]["decision"] == decision
    assert result["priority"]["confirmed"] == []


def test_replay_requires_independent_evidence_and_same_pool():
    spec = replay_spec()
    evidence = spec["trials"][1]["evidence"]
    evidence["confirmation_id"] = evidence["screen_id"]
    with pytest.raises(ValueError, match="Duplicate"):
        replay(spec)
    spec = replay_spec()
    spec["forecast"].pop()
    with pytest.raises(ValueError, match="same grid"):
        replay(spec)


def test_replay_rejects_contract_drift_and_duplicate_candidates():
    spec = replay_spec()
    spec["trials"][0] = copy.deepcopy(spec["trials"][1])
    spec["trials"][0]["id"] = "a"
    ev = spec["trials"][0]["evidence"]
    ev.update(screen_id="other", confirmation_id="other-confirm")
    with pytest.raises(ValueError, match="Duplicate candidate"):
        replay(spec)
    ev["benchmark"]["workload"]["dataset_revision"] = "other"
    with pytest.raises(ValueError, match="Incompatible"):
        replay(spec)


def test_replay_zero_device_budget_does_not_claim_rate():
    spec = replay_spec()
    spec["budget"]["max_device_hours"] = 0
    result = replay(spec)
    assert result["priority"]["confirmed_per_device_hour"] is None
    assert result["grid"]["stop_reason"] == "max_device_hours"


def test_replay_serving_goodput():
    spec = replay_spec()
    ev = spec["trials"][1]["evidence"]
    ev["checks"] = {
        "quality": "passed",
        "tail_latency": "failed",
        "failure_rate": "passed",
    }
    ev["benchmark"]["objective"]["metric"] = "goodput"
    ev["benchmark"]["measurement"]["boundary"] = "request_window"
    for arm in ev["benchmark"]["arms"]:
        arm["raw_metrics"]["unit"] = "requests/s"
    assert replay(spec)["trials"]["b"]["decision"] == "rejected"


def test_forecast_never_reads_trial_outcomes():
    spec = replay_spec()
    with pytest.raises(ValueError, match="fields"):
        recommend(spec)
    spec.pop("trials")
    assert recommend(spec)["next_candidate"] == "b"
    spec["forecast"][1]["seconds"] = 180
    assert recommend(spec)["next_candidate"] == "a"
    spec["budget"]["max_wall_seconds"] = 59
    assert recommend(spec)["next_candidate"] is None
    spec["forecast"][1]["pass_probability"] = 1.1
    with pytest.raises(ValueError, match="probability"):
        recommend(spec)


def test_forecast_keeps_integer_seconds_at_budget_boundary():
    spec = {
        "device_count": 1,
        "budget": {
            "max_device_hours": 10**16,
            "max_experiments": 1,
            "max_wall_seconds": 2**53,
        },
        "forecast": [{"id": "a", "seconds": 2**53 + 1, "pass_probability": 1}],
    }
    assert recommend(spec)["next_candidate"] is None


def test_kernel_replay_requires_a_verified_caller():
    spec = kernel_replay()
    assert replay(spec)["grid"]["confirmed"] == ["b"]
    ev = spec["trials"][1]["evidence"]
    ev["checks"]["dispatch"] = "unknown"
    assert replay(spec)["trials"]["b"]["decision"] == "inconclusive"
    ev["checks"]["numerics"] = "failed"
    assert replay(spec)["trials"]["b"]["decision"] == "rejected"
    ev["benchmark"]["measurement"]["boundary"] = "isolated_kernel"
    with pytest.raises(ValueError, match="caller"):
        replay(spec)


def test_kernel_replay_rejects_different_time_units_across_trials():
    spec = kernel_replay()
    other = copy.deepcopy(spec["trials"][1])
    other["id"] = "a"
    other["evidence"].update(screen_id="screen-a", confirmation_id="confirm-a")
    arms = other["evidence"]["benchmark"]["arms"]
    arms[1]["config_hash"] = "c" * 64
    for arm in arms:
        arm["raw_metrics"]["unit"] = "us"
    spec["trials"][0] = other
    with pytest.raises(ValueError, match="Incompatible"):
        replay(spec)


def test_kernel_replay_serving_uses_request_checks_and_minimizes_latency():
    spec = kernel_replay()
    ev = spec["trials"][1]["evidence"]
    benchmark = ev["benchmark"]
    benchmark["measurement"]["boundary"] = "end_to_end_request"
    benchmark["objective"]["constraints"] = []
    for arm in benchmark["arms"]:
        arm["raw_metrics"]["constraint_metrics"] = {}
    with pytest.raises(ValueError, match="gates"):
        replay(spec)
    ev["checks"] = dict.fromkeys(
        (
            "quality",
            "failure_rate",
            "tail_latency",
            "numerics",
            "dispatch",
            "representative_shapes",
        ),
        "passed",
    )
    assert replay(spec)["grid"]["confirmed"] == ["b"]
    ev["checks"]["tail_latency"] = "failed"
    assert replay(spec)["grid"]["confirmed"] == []
    benchmark["objective"]["direction"] = "maximize"
    with pytest.raises(ValueError, match="minimization"):
        replay(spec)


def test_replay_only_charges_visited_outcomes_in_each_order():
    spec = replay_spec()
    spec["budget"]["max_wall_seconds"] = 119
    result = replay(spec)
    assert result["grid"]["cost_by_outcome"] == {
        "oom": {"count": 1, "wall_seconds": 60, "device_hours": pytest.approx(1 / 60)}
    }
    assert set(result["priority"]["cost_by_outcome"]) == {"accepted"}
    assert result["priority"]["first_confirmed_seconds"] == 60
    assert result["grid"]["first_confirmed_seconds"] is None


@pytest.mark.parametrize("metric", ["effective_tokens_per_second", "goodput"])
def test_replay_cannot_certify_throughput_on_a_kernel_boundary(metric):
    spec = replay_spec()
    ev = spec["trials"][1]["evidence"]
    record = ev["benchmark"]
    record["measurement"]["boundary"] = "isolated_kernel"
    if metric == "goodput":
        record["objective"]["metric"] = metric
        for arm in record["arms"]:
            arm["raw_metrics"]["unit"] = "requests/s"
        ev["checks"] = dict.fromkeys(
            ("quality", "tail_latency", "failure_rate"), "passed"
        )
    with pytest.raises(ValueError, match="boundary"):
        replay(spec)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, "accepted"),
        ({"actual_implementation": "fallback"}, "rejected"),
        ({"actual_implementation": None}, "inconclusive"),
        ({"max_abs_error": 0.011}, "rejected"),
        ({"candidate_samples": [106] * 3}, "rejected"),
        ({"candidate_samples": [90, 101, 103]}, "inconclusive"),
    ],
)
def test_kernel_case_evidence_can_veto_a_faster_caller(change, expected):
    spec = kernel_case_replay()
    tail = spec["trials"][1]["evidence"]["kernel"]["cases"][1]
    tail["candidate_samples"] = [105] * 3  # Exactly the permitted regression.
    tail.update(change)
    report = replay(spec)
    trial = report["trials"]["b"]
    assert trial["comparison"]["decision"] == "accepted"
    assert trial["decision"] == expected
    assert trial["kernel"]["cases"]["tail"]["decision"] == expected
    assert report["grid"]["cost_by_outcome"][expected]["wall_seconds"] == 60


def test_kernel_missing_shape_and_evidence_reuse():
    spec = kernel_case_replay()
    cases = spec["trials"][1]["evidence"]["kernel"]["cases"]
    cases.pop()
    report = replay(spec)["trials"]["b"]
    assert report["decision"] == "inconclusive"
    assert report["kernel"]["missing"] == ["tail"]
    cases[0]["artifact_id"] = "confirm-1"
    with pytest.raises(ValueError, match="Duplicate"):
        replay(spec)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"reference_id": "different"}, "reference"),
        ({"case_id": "unseen"}, "Unplanned"),
        ({"case_id": "tail"}, "Duplicate"),
        ({"max_abs_error": False}, "max_abs_error"),
        ({"baseline_samples": [100] * 4}, "sample count"),
    ],
)
def test_kernel_rejects_incompatible_raw_observations(change, message):
    spec = kernel_case_replay()
    spec["trials"][1]["evidence"]["kernel"]["cases"][0].update(change)
    with pytest.raises(ValueError, match=message):
        replay(spec)


def test_kernel_case_checks_cannot_override_full_update_regression():
    spec = kernel_case_replay()
    evidence = spec["trials"][1]["evidence"]
    evidence["kernel"]["cases"][1]["candidate_samples"] = [80] * 3
    evidence["benchmark"]["arms"][1]["raw_metrics"]["samples"] = [102] * 3
    trial = replay(spec)["trials"]["b"]
    assert trial["kernel"]["decision"] == "accepted"
    assert trial["decision"] == "rejected"
    evidence["kernel"]["unit"] = "us"
    with pytest.raises(ValueError, match="unit"):
        replay(spec)


@pytest.mark.parametrize("fault", ["timeout", "p99", "attainment"])
def test_one_bad_window_blocks_goodput_despite_passed_manual_checks(fault):
    spec = serving_windows()
    result = replay(spec)["trials"]["b"]
    assert result["decision"] == "accepted"
    assert result["comparison"]["candidate"]["median"] == 2.5
    bench = spec["trials"][1]["evidence"]["benchmark"]
    rows = bench["arms"][1]["raw_metrics"]["windows"][0]["log"]["records"]
    if fault == "timeout":
        rows[1].update(
            status="timeout",
            ttft_seconds=None,
            latency_seconds=None,
            output_tokens=None,
        )
    elif fault == "p99":
        rows[0]["latency_seconds"] = 0.28
    else:
        for row in rows:
            row["ttft_seconds"] = 0.08
    report = replay(spec)
    assert report["priority"]["confirmed"] == []
    comparison = report["trials"]["b"]["comparison"]
    assert comparison["decision"] == "rejected"
    assert comparison["candidate"]["median"] == 2.5
    bad = comparison["evidence"]["candidate"][0]
    assert bad["blocked_by"] == [
        {"timeout": "failure_ratio", "p99": "p99_latency", "attainment": "attainment"}[
            fault
        ]
    ]
    assert bad["timeout_requests"] == int(fault == "timeout")


@pytest.mark.parametrize(
    "fault", ["replay_id", "request_id", "missing", "duplicate", "slo", "artifact"]
)
def test_raw_replay_rejects_relabelled_or_missing_evidence(fault):
    spec = serving_windows()
    ev = spec["trials"][1]["evidence"]
    bench = ev["benchmark"]
    win = bench["arms"][1]["raw_metrics"]["windows"][0]
    if fault == "replay_id":
        win["replay_id"] = "new"
    elif fault == "request_id":
        win["log"]["records"][0]["request_id"] = "changed"
    elif fault == "missing":
        win["log"]["records"].pop()
    elif fault == "duplicate":
        bench["measurement"]["evidence"]["request_ids"].append("x")
    elif fault == "slo":
        policy = bench["measurement"]["evidence"]
        policy["slo"] = dict.fromkeys(policy["slo"])
    else:
        win["artifact_id"] = ev["confirmation_id"]
    with pytest.raises(ValueError):
        replay(spec)


def test_serial_trial_cost_cannot_undercut_raw_windows():
    spec = serving_windows()
    spec["trials"][1]["seconds"] = 5.39
    with pytest.raises(ValueError, match="serial windows"):
        replay(spec)
    spec["trials"][1]["seconds"] = 5.4
    assert replay(spec)["trials"]["b"]["decision"] == "accepted"


def test_all_timeout_window_is_counted_as_zero_goodput():
    spec = serving_windows()
    bench = spec["trials"][1]["evidence"]["benchmark"]
    rows = bench["arms"][1]["raw_metrics"]["windows"][0]["log"]["records"]
    for row in rows:
        row.update(
            status="timeout",
            ttft_seconds=None,
            latency_seconds=None,
            output_tokens=None,
        )
    report = replay(spec)["trials"]["b"]["comparison"]
    assert report["candidate"]["min"] == 0
    assert report["decision"] == "rejected"
    assert report["evidence"]["candidate"][0]["latency_p99_ms"] is None


@pytest.mark.parametrize("serving", [True, False])
def test_raw_caller_recomputes_each_shape_without_exposing_vectors(serving):
    spec = raw_caller(serving)
    trial = replay(spec)["trials"]["b"]
    assert trial["decision"] == "accepted"
    assert trial["comparison"]["candidate"]["median"] == (160 if serving else 900)
    case = trial["kernel"]["cases"]["tail"]
    assert case["max_abs_error"] == 0.005
    assert case["baseline_max_abs_error"] == 0
    assert len(case["case_sha256"]) == 64
    assert "observations" not in case


@pytest.mark.parametrize(
    ("field", "value", "decision"),
    [
        ("actual_implementation", "fallback", "rejected"),
        ("actual_implementation", None, "inconclusive"),
        ("baseline_output", [0, 1.5], "rejected"),
        ("candidate_output", [0, 1.5], "rejected"),
        ("candidate_ms", 150, "inconclusive"),
    ],
)
def test_one_bad_kernel_observation_cannot_be_hidden_by_median(field, value, decision):
    spec = raw_caller()
    case = spec["trials"][1]["evidence"]["kernel"]["cases"][0]
    case["observations"][1][field] = value
    trial = replay(spec)["trials"]["b"]
    assert trial["comparison"]["decision"] == "accepted"
    assert trial["decision"] == decision


@pytest.mark.parametrize(
    "fault",
    ["length", "boolean", "empty", "count", "mix", "missing_cases", "wrong_unit"],
)
def test_raw_caller_requires_full_consistent_observations(fault):
    spec = raw_caller()
    ev = spec["trials"][1]["evidence"]
    case = ev["kernel"]["cases"][0]
    observations = case["observations"]
    if fault == "length":
        observations[0]["candidate_output"].pop()
    elif fault == "boolean":
        observations[0]["reference"][1] = True
    elif fault == "empty":
        observations[2]["reference"] = []
    elif fault == "count":
        observations.pop()
    elif fault == "mix":
        case["max_abs_error"] = 0
    elif fault == "wrong_unit":
        for arm in ev["benchmark"]["arms"]:
            arm["raw_metrics"]["unit"] = "s"
        ev["kernel"]["unit"] = "s"
    else:
        del spec["kernel_cases"]
        del ev["kernel"]
    with pytest.raises(ValueError):
        replay(spec)


def test_environment_artifact_cannot_confirm_a_case():
    spec = kernel_case_replay()
    ev = spec["trials"][1]["evidence"]
    ev["kernel"]["cases"][0]["artifact_id"] = ev["benchmark"]["arms"][0][
        "environment_artifact"
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        replay(spec)


def test_case_regression_at_decimal_limit_is_allowed():
    spec = kernel_case_replay()
    case = spec["trials"][1]["evidence"]["kernel"]["cases"][1]
    case.update(baseline_samples=[1.0] * 3, candidate_samples=[1.05] * 3)
    assert replay(spec)["trials"]["b"]["decision"] == "accepted"


def test_rl_uses_full_iteration_wall_and_keeps_oom_cost():
    spec = rl_replay()
    result = replay(spec)
    review = result["trials"]["b"]
    assert review["decision"] == "accepted"
    report = review["comparison"]
    assert report["baseline"]["median"] == 16
    assert report["candidate"]["median"] == pytest.approx(16 / 0.9)
    window = report["evidence"]["candidate"][1]
    assert window["wall_seconds"] == 0.9
    assert window["stale_sample_ratio"] == 0.1
    assert window["accepted_samples"] == 16
    assert window["unaccepted_nonstale_samples"] == 2
    assert result["grid"]["first_confirmed_seconds"] == 120
    assert result["grid"]["cost_by_outcome"]["oom"]["wall_seconds"] == 60
    spec["trials"][1]["seconds"] = 5
    with pytest.raises(ValueError, match="serial windows"):
        replay(spec)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"stale_samples": 3}, "stale_ratio"),
        ({"accepted_samples": 0}, "acceptance_ratio"),
    ],
)
def test_bad_rl_window_outweighs_positive_median(change, reason):
    spec = rl_replay()
    ev = spec["trials"][1]["evidence"]
    ev["benchmark"]["arms"][1]["raw_metrics"]["windows"][0]["log"]["iteration"].update(
        change
    )
    trial = replay(spec)["trials"]["b"]
    assert trial["comparison"]["relative_improvement"] > 0
    assert trial["decision"] == "rejected"
    assert reason in trial["comparison"]["evidence"]["candidate"][0]["blocked_by"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("reward_semantics_hash", "changed"),
        ("device_count", True),
        ("effective_tokens", 511),
        ("policy_version", 8),
        ("generated_samples", 21),
    ],
)
def test_rl_refuses_drift_in_budget_and_semantics(key, value):
    spec = rl_replay()
    bench = spec["trials"][1]["evidence"]["benchmark"]
    raw = bench["arms"][0]["raw_metrics"]["windows"][0]["log"]
    (raw["iteration"] if key in raw["iteration"] else raw)[key] = value
    with pytest.raises(ValueError, match=key):
        replay(spec)


def test_rl_checks_require_independent_semantic_review_and_raw_records():
    spec = rl_replay()
    ev = spec["trials"][1]["evidence"]
    ev["checks"]["reward_quality"] = "unknown"
    assert replay(spec)["trials"]["b"]["decision"] == "inconclusive"
    ev["checks"]["training_semantics"] = "failed"
    assert replay(spec)["trials"]["b"]["decision"] == "rejected"
    del ev["checks"]["training_semantics"]
    with pytest.raises(ValueError, match="gates"):
        replay(spec)
    del ev["benchmark"]["measurement"]["evidence"]
    with pytest.raises(ValueError, match="raw"):
        replay(spec)


def test_rl_peak_memory_gate_covers_every_rank_window():
    spec = rl_replay()
    bench = spec["trials"][1]["evidence"]["benchmark"]
    bench["arms"][0]["raw_metrics"]["windows"][1]["log"]["peak_memory_bytes"] = 1001
    assert replay(spec)["trials"]["b"]["decision"] == "rejected"
    del bench["objective"]["constraints"]
    with pytest.raises(ValueError, match="memory"):
        replay(spec)


def test_rl_replay_cli_uses_only_offline_input(tmp_path):
    path = tmp_path / "rl.json"
    path.write_text(json.dumps(rl_replay()))
    result = subprocess.check_output(
        [sys.executable, "-S", "-m", "autoresearch.workflow.replay", str(path)],
        text=True,
    )
    report = json.loads(result)
    assert report["grid"]["first_confirmed_seconds"] == 120
    assert report["trials"]["b"]["decision"] == "accepted"
