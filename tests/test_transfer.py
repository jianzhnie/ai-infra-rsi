"""Validate independent searches, held-out work and matched budgets."""

import copy
import json
import sys
from pathlib import Path

import pytest
from workflow_samples import (
    kernel_case_replay,
    kernel_replay,
    raw_caller,
    replay_spec,
    rl_replay,
    training_windows,
)

from autoresearch.common.json_io import read_json
from autoresearch.workflow import transfer


def transfer_plan():
    return read_json(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/improve-optimization-skills/templates/transfer-plan.json"
    )


def search_run(arm, repeat="seed-1"):
    plan = transfer_plan()
    return {
        "task_id": plan["tasks"][0]["task_id"],
        "repeat_id": repeat,
        "arm": arm,
        "agent_revision": None if arm == "sweep" else plan["agent_revision"],
        "evaluator_revision": plan["evaluator_revision"],
        "rule_revision": plan["rule_revision"] if arm == "treatment" else None,
        "trials": replay_spec()["trials"],
    }


def test_transfer_counts_failed_trials_and_missing_searches():
    plan = transfer_plan()
    plan["repeat_ids"].append("seed-2")
    control = search_run("control")
    control["trials"].pop()
    result = transfer.compare(plan, [control, search_run("treatment")])
    assert result["decision"] == "human_review_required"
    assert result["pair_counts"] == {"treatment_only": 1, "unpaired": 1}
    assert result["arms"]["treatment"]["success_rate"] == 0.5
    assert result["arms"]["sweep"]["not_recorded"] == 2
    assert result["arms"]["control"]["device_hours"] == pytest.approx(1 / 60)
    pair = result["pairs"][0]
    assert pair["control"]["outcomes"] == {"a": "oom"}
    assert pair["treatment"]["first_confirmed_seconds"] == 120
    assert pair["treatment"]["best_median"] == 111
    assert pair["relative_improvement"] is None


def test_transfer_pairs_by_key_and_reports_each_search_separately():
    plan = transfer_plan()
    control, treatment, sweep = (
        search_run(arm) for arm in ("control", "treatment", "sweep")
    )
    for arm, run, median in (
        ("control", control, 110),
        ("treatment", treatment, 121),
        ("sweep", sweep, 122),
    ):
        ev = run["trials"][1]["evidence"]
        ev.update(screen_id=f"{arm}/screen", confirmation_id=f"{arm}/confirm")
        ev["benchmark"]["arms"][1]["raw_metrics"]["samples"] = [median] * 3
    treatment["trials"].reverse()
    pair = transfer.compare(plan, [treatment, sweep, control])["pairs"][0]
    assert pair["outcome"] == "both_confirmed"
    assert pair["relative_improvement"] == pytest.approx(0.1)
    assert pair["sweep"]["best_median"] == 122
    assert pair["treatment"]["first_confirmed_seconds"] == 60
    assert pair["treatment"]["wall_seconds"] == 120


def test_transfer_minimizes_caller_latency_and_includes_unknown_gates():
    plan = transfer_plan()
    task = plan["tasks"][0]
    spec = kernel_replay()
    record = spec["trials"][1]["evidence"]["benchmark"]
    task.update(
        objective=record["objective"], measurement=record["measurement"], unit="ms"
    )
    control, treatment = search_run("control"), search_run("treatment")
    control["trials"] = spec["trials"]
    treatment["trials"] = kernel_replay()["trials"]
    ev = treatment["trials"][1]["evidence"]
    ev.update(screen_id="second-screen", confirmation_id="second-confirm")
    ev["benchmark"]["arms"][1]["raw_metrics"]["samples"] = [81] * 3
    result = transfer.compare(plan, [control, treatment])
    assert result["pairs"][0]["relative_improvement"] == pytest.approx(0.1)
    ev["checks"]["dispatch"] = "unknown"
    result = transfer.compare(plan, [control, treatment])
    assert result["pair_counts"] == {"control_only": 1}
    assert result["pairs"][0]["treatment"]["outcomes"]["b"] == "inconclusive"


@pytest.mark.parametrize(
    "field", ["agent_revision", "evaluator_revision", "rule_revision"]
)
def test_transfer_refuses_changed_experiment(field):
    run = search_run("control")
    run[field] = "changed"
    with pytest.raises(ValueError, match=field):
        transfer.compare(transfer_plan(), [run])


@pytest.mark.parametrize(
    "field", ["max_experiments", "max_wall_seconds", "max_device_hours"]
)
def test_transfer_cannot_trim_failed_trials_to_fit_budget(field):
    plan = transfer_plan()
    plan["tasks"][0]["budget"][field] = 1 if field == "max_experiments" else 0.01
    with pytest.raises(ValueError, match="budget"):
        transfer.compare(plan, [search_run("treatment")])


def test_transfer_rejects_leakage_drift_and_resubmissions():
    plan = transfer_plan()
    control = search_run("control")
    with pytest.raises(ValueError, match="develop"):
        transfer.compare(plan | {"source_task_ids": [control["task_id"]]}, [])
    with pytest.raises(ValueError, match="Duplicate search"):
        transfer.compare(plan, [control, control])
    with pytest.raises(ValueError, match="Duplicate screen"):
        transfer.compare(plan, [control, search_run("treatment")])
    with pytest.raises(ValueError, match="outside"):
        transfer.compare(plan | {"include_sweep": False}, [search_run("sweep")])
    with pytest.raises(ValueError, match="outside"):
        transfer.compare(plan, [search_run("control", "new-seed")])
    plan["tasks"][0]["workload"]["dataset_revision"] = "new"
    with pytest.raises(ValueError, match="Incompatible"):
        transfer.compare(plan, [control])


def test_transfer_cli_checks_plan_before_observing_results(
    tmp_path, capsys, monkeypatch
):
    path = tmp_path / "plan.json"
    plan = transfer_plan()
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(sys, "argv", ["transfer", str(path)])
    transfer.main()
    assert json.loads(capsys.readouterr().out)["planned_pairs"] == 1
    runs = tmp_path / "runs.json"
    runs.write_text("[]")
    monkeypatch.setattr(sys, "argv", ["transfer", str(path), str(runs)])
    transfer.main()
    result = json.loads(capsys.readouterr().out)
    assert result["pair_counts"] == {"unpaired": 1}
    assert result["pairs"][0]["control"] is None
    del plan["tasks"][0]["objective"]["acceptance"]
    path.write_text(json.dumps(plan))
    with pytest.raises(SystemExit, match="1"):
        transfer.main()
    output = capsys.readouterr()
    assert "thresholds" in output.err and not output.out


def test_transfer_mixed_tasks_use_distinct_gates_and_keep_all_repeats():
    plan = transfer_plan()
    serving = copy.deepcopy(plan["tasks"][0])
    serving.update(task_id="serving", unit="requests/s")
    serving["measurement"]["boundary"] = "request_window"
    serving["objective"].update(metric="goodput", constraints=[])
    plan["tasks"].append(serving)
    run = search_run("treatment")
    run["task_id"] = "serving"
    ev = run["trials"][1]["evidence"]
    ev["checks"] = dict.fromkeys(("quality", "failure_rate", "tail_latency"), "passed")
    bench = ev["benchmark"]
    for field in ("task_id", "objective", "measurement"):
        bench[field] = serving[field]
    for arm in bench["arms"]:
        arm["raw_metrics"].update(unit="requests/s", constraint_metrics={})
    result = transfer.compare(plan, [run])
    assert [pair["unit"] for pair in result["pairs"]] == ["tokens/s", "requests/s"]
    assert result["arms"]["treatment"]["success_rate"] == 0.5
    assert result["pair_counts"] == {"unpaired": 2}
    serving["measurement"]["boundary"] = "isolated_kernel"
    with pytest.raises(ValueError, match="boundary"):
        transfer.compare(plan, [])


def test_transfer_keeps_first_success_and_best_success_separate():
    plan = transfer_plan()
    run = search_run("treatment")
    trials = run["trials"]
    trials[0] = copy.deepcopy(trials[1])
    trials[0]["id"] = "a"
    ev = trials[0]["evidence"]
    ev.update(screen_id="a-screen", confirmation_id="a-confirm")
    candidate = ev["benchmark"]["arms"][1]
    candidate["config_hash"] = "c" * 64
    candidate["raw_metrics"]["samples"] = [106] * 3
    result = transfer.compare(plan, [run])["pairs"][0]["treatment"]
    assert result["first_confirmed_seconds"] == 60
    assert result["best_id"] == "b"
    assert result["best_median"] == 111


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("unit", "requests/s", "unit"),
        ("task_id", "synthetic-development ", "whitespace"),
    ],
)
def test_transfer_checks_planned_tasks_without_results(field, value, message):
    plan = transfer_plan()
    plan["tasks"][0][field] = value
    with pytest.raises(ValueError, match=message):
        transfer.validate_plan(plan)


def test_transfer_no_confirmation_keeps_failed_and_inconclusive_costs():
    control, treatment = search_run("control"), search_run("treatment")
    control["trials"].pop()
    treatment["trials"][1]["evidence"]["checks"]["loss"] = "unknown"
    result = transfer.compare(transfer_plan(), [control, treatment])
    assert result["pair_counts"] == {"neither_confirmed": 1}
    assert result["arms"]["treatment"]["trial_counts"] == {"oom": 1, "inconclusive": 1}
    assert result["arms"]["treatment"]["wall_seconds"] == 120
    assert result["pairs"][0]["treatment"]["first_confirmed_seconds"] is None


def test_transfer_charges_fractional_failures_across_searches():
    plan = transfer_plan()
    plan["repeat_ids"].append("seed-2")
    first, second = search_run("control"), search_run("control", "seed-2")
    for run, seconds in [(first, 0.1), (second, 0.2)]:
        run["trials"] = [
            {"id": "t", "status": "timeout", "seconds": seconds, "evidence": None}
        ]
    result = transfer.compare(plan, [first, second, search_run("treatment")])
    assert result["arms"]["control"]["wall_seconds"] == 0.3
    assert result["arms"]["control"]["cost_by_outcome"]["timeout"] == {
        "count": 2,
        "wall_seconds": 0.3,
        "device_hours": pytest.approx(0.3 / 3600),
    }
    run = result["pairs"][0]["treatment"]
    assert run["cost_by_outcome"]["oom"]["wall_seconds"] == 60
    assert run["first_confirmed_device_hours"] == pytest.approx(120 / 3600)


def test_kernel_shape_regression_cannot_win_a_transfer_search():
    spec = kernel_case_replay()
    plan = transfer_plan()
    task = plan["tasks"][0]
    record = spec["trials"][1]["evidence"]["benchmark"]
    task.update(
        objective=record["objective"], unit="ms", kernel_cases=spec["kernel_cases"]
    )
    run = search_run("treatment")
    run["trials"] = spec["trials"]
    result = transfer.compare(plan, [run])
    arm = result["pairs"][0]["treatment"]
    assert arm["best_id"] is None
    assert arm["kernel_reviews"]["b"]["cases"]["tail"]["failures"] == [
        "caller_regression"
    ]
    assert arm["cost_by_outcome"]["rejected"]["wall_seconds"] == 60


def plan_v2():
    return read_json(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/improve-optimization-skills/templates/transfer-plan-v2.json"
    )


def observed_run(plan, arm):
    run = search_run(arm)
    ev = run["trials"][1]["evidence"]
    ev.update(screen_id=f"{arm}/screen", confirmation_id=f"{arm}/confirmation")
    return run | {
        "run_id": f"{arm}/receipt",
        "plan_sha256": transfer.compare(plan, [])["plan_sha256"],
        "rule_observation": "applied" if arm == "treatment" else "absent",
        "termination": "completed",
    }


@pytest.mark.parametrize("field", ["device", "framework"])
def test_transfer_v2_rejects_padding_in_holdout_identity(field):
    plan = plan_v2()
    task = copy.deepcopy(plan["tasks"][0])
    task["task_id"] = "renamed"
    task["baseline"]["environment"][field] += " "
    plan["tasks"].append(task)
    with pytest.raises(ValueError, match="whitespace"):
        transfer.compare(plan, [])


@pytest.mark.parametrize("reverse", [False, True])
def test_snapshot_id_is_bound_to_one_environment_across_held_out_tasks(reverse):
    plan = plan_v2()
    task = copy.deepcopy(plan["tasks"][0])
    task["task_id"] = "other-device"
    task["baseline"]["environment"]["device"] = "other"
    plan["tasks"].append(task)
    control = observed_run(plan, "control")
    treatment = observed_run(plan, "treatment")
    treatment["task_id"] = task["task_id"]
    record = treatment["trials"][1]["evidence"]["benchmark"]
    record["task_id"] = task["task_id"]
    for arm in record["arms"]:
        arm["environment"]["device"] = "other"
    runs = [treatment, control] if reverse else [control, treatment]
    with pytest.raises(ValueError, match="environment_artifact"):
        transfer.compare(plan, runs)
    for arm in record["arms"]:
        arm["environment_artifact"] = "other-device/snapshot"
    report = transfer.compare(plan, runs)
    assert report["arms"]["treatment"]["confirmed"] == 1
    assert report["arms"]["control"]["confirmed"] == 1


def test_transfer_v2_blocks_renamed_development_workloads():
    plan = plan_v2()
    plan["source_workloads"]["alias"] = plan["tasks"][0]["workload"]
    with pytest.raises(ValueError, match="workload.*develop"):
        transfer.validate_plan(plan)


def test_transfer_v2_excludes_stale_or_duplicate_search_receipts():
    plan = plan_v2()
    run = observed_run(plan, "control")
    other = observed_run(plan, "treatment")
    other["run_id"] = run["run_id"]
    with pytest.raises(ValueError, match="Duplicate"):
        transfer.compare(plan, [run, other])
    plan["tasks"][0]["budget"]["max_wall_seconds"] += 1
    with pytest.raises(ValueError, match="plan_sha256"):
        transfer.compare(plan, [run])


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("rule_observation", "absent", "rule_observation"),
        ("rule_observation", "unknown", "rule_observation"),
        ("termination", "interrupted", "interrupted"),
    ],
)
def test_excluded_runs_keep_actual_costs(field, value, reason):
    plan = plan_v2()
    treatment = observed_run(plan, "treatment")
    treatment[field] = value
    result = transfer.compare(plan, [observed_run(plan, "control"), treatment])
    assert result["arms"]["treatment"]["confirmed"] == 0
    assert result["arms"]["treatment"]["excluded"] == 1
    assert result["arms"]["treatment"]["wall_seconds"] == 120
    assert result["pairs"][0]["treatment"]["exclusions"] == [reason]
    assert result["pair_counts"] == {"excluded": 1}


def test_transfer_distinguishes_sweep_from_control_and_first_success_from_best():
    plan = plan_v2()
    control, treatment, sweep = (
        observed_run(plan, arm) for arm in ("control", "treatment", "sweep")
    )
    for run, median in [(control, 110), (treatment, 121), (sweep, 125)]:
        run["trials"][1]["evidence"]["benchmark"]["arms"][1]["raw_metrics"][
            "samples"
        ] = [median] * 3
    treatment["trials"].reverse()
    result = transfer.compare(plan, [control, treatment, sweep])
    row = result["pairs"][0]
    assert row["relative_improvement"] == pytest.approx(0.1)
    assert row["first_confirmed_seconds_saved"] == 60
    assert row["vs_sweep"]["relative_improvement"] == pytest.approx(-4 / 125)
    assert result["task_summaries"]["synthetic-v2"]["sweep"][
        "median_relative_improvement"
    ] == pytest.approx(-4 / 125)


def test_transfer_baseline_drift_excludes_only_affected_pair():
    plan = plan_v2()
    control = observed_run(plan, "control")
    arms = control["trials"][1]["evidence"]["benchmark"]["arms"]
    arms[0]["raw_metrics"]["samples"] = [80] * 3
    pair = transfer.compare(
        plan, [control, observed_run(plan, "treatment"), observed_run(plan, "sweep")]
    )["pairs"][0]
    assert pair["outcome"] == "excluded"
    assert pair["relative_improvement"] is None
    assert pair["baseline_drift"] == pytest.approx(21 / 101)
    assert pair["vs_sweep"]["outcome"] == "both_confirmed"


def test_transfer_v2_overrun_is_not_a_win_and_does_not_hide_failure_costs():
    plan = plan_v2()
    plan["tasks"][0]["budget"].update(
        max_wall_seconds=119, max_experiments=1, max_device_hours=0.02
    )
    run = observed_run(plan, "treatment")
    control = observed_run(plan, "control")
    control["trials"].pop()
    result = transfer.compare(plan, [control, run])
    row = result["pairs"][0]
    assert row["outcome"] == "excluded"
    assert row["treatment"]["wall_seconds"] == 120
    assert result["arms"]["treatment"]["confirmed"] == 0
    assert set(row["treatment"]["exclusions"]) == {
        "max_experiments",
        "max_wall_seconds",
        "max_device_hours",
    }


def test_transfer_paired_success_delta_excludes_missing_repeats():
    plan = plan_v2()
    plan["repeat_ids"].append("seed-2")
    control = observed_run(plan, "control")
    control["trials"].pop()
    result = transfer.compare(plan, [control, observed_run(plan, "treatment")])
    assert result["arms"]["treatment"]["success_rate"] == 0.5
    summary = result["task_summaries"]["synthetic-v2"]
    assert summary["control"]["eligible_pairs"] == 1
    assert summary["control"]["paired_success_rate_delta"] == 1.0
    assert summary["control"]["median_relative_improvement"] is None
    assert summary["sweep"]["paired_success_rate_delta"] is None


def test_v2_plan_rejects_alias_repetitions_and_requires_kernel_cases():
    plan = plan_v2()
    task = plan["tasks"][0]
    plan["tasks"].append(task | {"task_id": "renamed"})
    with pytest.raises(ValueError, match="Duplicate holdout workload"):
        transfer.validate_plan(plan)
    plan["tasks"].pop()
    record = kernel_replay()["trials"][1]["evidence"]["benchmark"]
    task.update(unit="ms", objective=record["objective"])
    with pytest.raises(ValueError, match="kernel_cases"):
        transfer.validate_plan(plan)
    task["kernel_cases"] = kernel_case_replay()["kernel_cases"]
    run = observed_run(plan, "treatment")
    run["trials"] = kernel_case_replay()["trials"]
    assert transfer.compare(plan, [run])["arms"]["treatment"]["confirmed"] == 0


def test_transfer_hash_ignores_json_key_order_and_validates_failed_runs():
    plan = plan_v2()
    run = observed_run(plan, "control")
    run["trials"].pop()
    reordered = dict(reversed(list(plan.items())))
    assert transfer.compare(reordered, [run])["plan_sha256"] == run["plan_sha256"]
    run["plan_sha256"] = "wrong"
    with pytest.raises(ValueError, match="plan_sha256"):
        transfer.compare(plan, [run])


def test_transfer_incomplete_evidence_does_not_discard_timeout_costs():
    plan = plan_v2()
    plan["include_sweep"] = False
    control = observed_run(plan, "control")
    control.update(rule_observation="applied", termination="interrupted")
    control["trials"] = [
        {"id": "a", "status": "timeout", "seconds": 120, "evidence": None}
    ]
    report = transfer.compare(plan, [control, observed_run(plan, "treatment")])
    pair = report["pairs"][0]
    assert pair["outcome"] == "excluded"
    assert pair["control"]["exclusions"] == ["interrupted", "rule_observation"]
    assert (
        report["arms"]["control"]["cost_by_outcome"]["timeout"]["wall_seconds"] == 120
    )
    assert "vs_sweep" not in pair


def test_transfer_binds_raw_work_and_prevents_reusing_windows():
    plan = plan_v2()
    task = plan["tasks"][0]
    task["measurement"] = training_windows()["measurement"]
    runs = [observed_run(plan, arm) for arm in ("control", "treatment")]
    for run in runs:
        run["trials"][1]["evidence"]["benchmark"] = training_windows()
    with pytest.raises(ValueError, match="Duplicate"):
        transfer.compare(plan, runs)
    record = runs[1]["trials"][1]["evidence"]["benchmark"]
    for arm in record["arms"]:
        for window in arm["raw_metrics"]["windows"]:
            window["artifact_id"] = "treatment/" + window["artifact_id"]
    result = transfer.compare(plan, runs)
    assert result["pairs"][0]["control"]["outcomes"]["b"] == "accepted"
    window = result["pairs"][0]["control"]["window_reviews"]["b"]["baseline"][1]
    assert window["sample"] == 100 and window["artifact_id"] == "baseline/update-1"
    alias = result["pairs"][0]["treatment"]["window_reviews"]["b"]["baseline"][1]
    assert alias["same_log_as"] == window["artifact_id"]
    record["measurement"]["evidence"]["updates"][0]["step"] += 1
    for arm in record["arms"]:
        for window in arm["raw_metrics"]["windows"]:
            window["log"]["records"][0]["step"] += 1
    with pytest.raises(ValueError, match="Incompatible"):
        transfer.compare(plan, runs)


def test_plan_preflight_rejects_invalid_window_policy_even_without_runs():
    plan = plan_v2()
    task = plan["tasks"][0]
    task["measurement"] = training_windows()["measurement"]
    task["measurement"]["evidence"]["updates"][0]["step"] = False
    with pytest.raises(ValueError, match="step"):
        transfer.compare(plan, [])


def test_raw_serving_kernel_review_keeps_failed_observation_costs():
    spec = raw_caller(serving=True)
    ev = spec["trials"][1]["evidence"]
    bench = ev["benchmark"]
    plan = plan_v2()
    plan["tasks"][0].update(
        measurement=bench["measurement"],
        objective=bench["objective"],
        unit="ms",
        kernel_cases=spec["kernel_cases"],
    )
    run = observed_run(plan, "treatment")
    run["trials"] = spec["trials"]
    rows = ev["kernel"]["cases"][1]["observations"]
    rows[0]["actual_implementation"] = "fallback"
    rows[1]["actual_implementation"] = None
    report = transfer.compare(plan, [run])["pairs"][0]["treatment"]
    assert report["kernel_reviews"]["b"]["cases"]["tail"]["failures"] == ["dispatch"]
    assert report["window_reviews"]["b"]["candidate"][0]["sample"] == 160
    assert report["cost_by_outcome"]["rejected"]["wall_seconds"] == 60
    del plan["tasks"][0]["kernel_cases"]
    with pytest.raises(ValueError, match="kernel_cases"):
        transfer.compare(plan, [])


@pytest.mark.parametrize("reverse", [False, True])
def test_environment_id_cannot_be_used_as_another_run_receipt(reverse):
    plan = plan_v2()
    control, treatment = (observed_run(plan, arm) for arm in ("control", "treatment"))
    control["trials"][1]["evidence"]["benchmark"]["arms"][0]["environment_artifact"] = (
        treatment["run_id"]
    )
    runs = [control, treatment]
    with pytest.raises(ValueError, match="Duplicate"):
        transfer.compare(plan, runs[::-1] if reverse else runs)


def test_held_out_rl_plan_is_checked_before_search_and_replayed():
    plan = plan_v2()
    spec = rl_replay()
    data = spec["trials"][1]["evidence"]["benchmark"]
    task = plan["tasks"][0]
    task.update(
        {
            field: data[field]
            for field in ("objective", "workload", "measurement", "task_id")
        },
        unit="samples/s",
    )
    run = observed_run(plan, "treatment")
    run.update(task_id=task["task_id"], trials=spec["trials"])
    result = transfer.compare(plan, [run])
    assert result["pairs"][0]["treatment"]["best_median"] == pytest.approx(16 / 0.9)
    assert result["pair_counts"] == {"unpaired": 1}
    task["measurement"]["evidence"]["max_stale_ratio"] = 1.1
    with pytest.raises(ValueError, match="max_stale_ratio"):
        transfer.compare(plan, [])
