"""Experiment ledgers preserve failures, lineage, costs, and stop conditions."""

import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.workflow.experiments import budget_status, validate_records


def experiment(experiment_id="baseline"):
    return {
        "experiment_id": experiment_id,
        "parent_id": None,
        "hypothesis": "synthetic baseline",
        "skill_ids": ["profile-whole-update"],
        "code_revision": "synthetic-code",
        "config_hash": "a" * 64,
        "environment_hash": "c" * 64,
        "workload_hash": "d" * 64,
        "command_artifact": "baseline/command.txt",
        "status": "passed",
        "metrics_artifact": "baseline/metrics.json",
        "correctness_artifact": "baseline/validation.json",
        "device_hours": 1.5,
        "wall_seconds": 3600,
        "decision": "not_decided",
        "reason": "baseline recorded",
        "rollback_ref": "baseline/config.json",
    }


def budget():
    return {
        "max_experiments": 3,
        "max_device_hours": 4,
        "max_wall_seconds": 10000,
    }


def test_valid_ledger_reports_remaining_budget() -> None:
    result = budget_status([experiment()], budget())
    assert result["can_start"]
    assert result["device_hours"] == 1.5
    assert result["started_experiments"] == 1


def test_failed_experiment_remains_in_ledger_and_consumes_budget() -> None:
    failed = experiment("candidate-001")
    failed.update(
        parent_id="baseline",
        status="failed",
        metrics_artifact=None,
        correctness_artifact=None,
        decision="rejected",
        reason="loss gate failed",
        device_hours=2.5,
    )
    result = budget_status([experiment(), failed], budget())
    assert not result["can_start"]
    assert result["stop_reasons"] == ["device_budget_reached"]


def test_running_or_trial_limit_prevents_another_start() -> None:
    running = experiment("candidate-001")
    running.update(
        parent_id="baseline",
        status="running",
        metrics_artifact=None,
        correctness_artifact=None,
        decision="not_decided",
        reason="launched by external executor",
    )
    assert (
        "experiment_already_running"
        in budget_status([experiment(), running], budget())["stop_reasons"]
    )
    limited = budget()
    limited["max_experiments"] = 1
    assert budget_status([experiment()], limited)["stop_reasons"] == [
        "experiment_limit_reached"
    ]


def test_passed_experiment_requires_correctness_and_metrics() -> None:
    record = experiment()
    record["correctness_artifact"] = None
    with pytest.raises(ValueError, match="correctness_artifact"):
        validate_records([record])


def test_parent_must_reference_an_earlier_experiment() -> None:
    record = experiment("candidate-001")
    record["parent_id"] = "missing"
    with pytest.raises(ValueError, match="earlier"):
        validate_records([record])


def test_unfinished_experiment_cannot_be_accepted() -> None:
    record = experiment()
    record.update(status="planned", decision="accepted")
    with pytest.raises(ValueError, match="not_decided"):
        validate_records([record])


def test_zero_time_limits_stop_even_an_empty_ledger() -> None:
    limits = budget()
    limits.update(max_device_hours=0, max_wall_seconds=0)
    assert budget_status([], limits)["stop_reasons"] == [
        "device_budget_reached",
        "wall_budget_reached",
    ]


@pytest.mark.parametrize("field", ["status", "decision"])
def test_ledger_rejects_non_text_states(field) -> None:
    record = experiment()
    record[field] = {}
    with pytest.raises(ValueError, match=field):
        validate_records([record])


def test_ledger_cli_identifies_duplicate_key_on_physical_line(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text('\n{"status":"failed","status":"passed"}\n')
    result = subprocess.run(
        [sys.executable, "-S", "-m", "autoresearch.workflow.experiments", str(path)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert f"{path}:2" in result.stderr
    assert "status" in result.stderr


@pytest.mark.parametrize("status", ["failed", "blocked", "inconclusive"])
def test_only_passed_records_can_be_accepted(status):
    record = experiment() | {"status": status, "decision": "accepted"}
    with pytest.raises(ValueError, match="passed"):
        validate_records([record])


def test_fractional_costs_stop_exactly_at_both_limits():
    records = [
        experiment(str(i)) | {"device_hours": cost, "wall_seconds": cost}
        for i, cost in enumerate([0.7, 0.1])
    ]
    limits = {"max_experiments": 3, "max_device_hours": 0.8, "max_wall_seconds": 0.8}
    result = budget_status(records, limits)
    assert not result["can_start"]
    assert result["stop_reasons"] == ["device_budget_reached", "wall_budget_reached"]


def test_planned_record_cannot_hide_costs():
    planned = experiment() | {"status": "planned"}
    with pytest.raises(ValueError, match="planned"):
        budget_status([planned], budget())
    planned.update(device_hours=0, wall_seconds=0)
    assert budget_status([planned], budget())["cost_by_status"] == {}


def test_ledger_separates_failed_blocked_and_unresolved_costs():
    rows = [
        experiment(status)
        | {"status": status, "wall_seconds": 123, "device_hours": 0.1}
        for status in ("failed", "blocked", "inconclusive", "running")
    ]
    result = budget_status(rows, budget())
    assert result["cost_by_status"] == {
        row["status"]: {"count": 1, "wall_seconds": 123, "device_hours": 0.1}
        for row in rows
    }
    assert result["device_hours"] == 0.4
