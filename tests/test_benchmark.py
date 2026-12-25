"""Benchmark records reject ambiguous or invalid measurements."""

import copy
import json
import sys
from pathlib import Path

import pytest

from autoresearch.benchmarks.gemm import bf16_row, gemm_tflops, median_latency_us
from autoresearch.common.json_io import read_json
from autoresearch.workflow import transfer
from autoresearch.workflow.benchmark import validate
from autoresearch.workflow.replay import recommend, replay


def sample():
    # Synthetic unit-test input, never a hardware measurement.
    return {
        "version": 1,
        "task_id": "synthetic",
        "command": "not executed",
        "metric": "latency",
        "unit": "us",
        "timing_boundary": "synthetic op",
        "cache": "synthetic",
        "graph": "synthetic",
        "workload": "synthetic",
        "warmup": 0,
        "environment": {
            "device": "synthetic",
            "device_count": 1,
            "topology": "single",
            "driver": "n/a",
            "runtime": "n/a",
            "compiler": "n/a",
            "framework": "n/a",
        },
        "baseline": {"revision": "synthetic-base", "samples": [12, 14, 13]},
        "candidate": {"revision": "synthetic-candidate", "samples": [10, 11, 9]},
    }


def test_summary_and_fingerprint_are_stable() -> None:
    record = sample()
    result = validate(record)
    assert result["latency_speedup"] == 1.3
    assert result["baseline"]["count"] == 3
    record["environment"] = dict(reversed(list(record["environment"].items())))
    assert validate(record)["environment_sha256"] == result["environment_sha256"]
    record["environment"]["driver"] = "changed"
    assert validate(record)["environment_sha256"] != result["environment_sha256"]


@pytest.mark.parametrize(
    "samples", [[1], [0, 1], [-1, 2], [True, 2], [float("nan"), 2], [float("inf"), 2]]
)
def test_bad_samples_are_rejected(samples) -> None:
    record = sample()
    record["candidate"]["samples"] = samples
    with pytest.raises(ValueError):
        validate(record)


def test_baseline_and_candidate_must_identify_distinct_revisions() -> None:
    record = sample()
    record["candidate"]["revision"] = record["baseline"]["revision"]
    with pytest.raises(ValueError, match="revisions must differ"):
        validate(record)


def test_environment_does_not_accept_arbitrary_environment_variables() -> None:
    record = sample()
    record["environment"]["SECRET_TOKEN"] = "must not archive"
    with pytest.raises(ValueError):
        validate(record)


def sample_v2():
    # Synthetic unit-test input, never a hardware measurement.
    environment = {
        "device": "synthetic",
        "device_count": 1,
        "topology": "single",
        "driver": "n/a",
        "runtime": "n/a",
        "compiler": "n/a",
        "framework": "n/a",
    }
    return {
        "version": 2,
        "task_id": "synthetic-v2",
        "objective": {
            "metric": "effective_tokens_per_second",
            "direction": "maximize",
            "constraints": [{"metric": "peak_memory_bytes", "op": "<=", "value": 1000}],
            "acceptance": {
                "minimum_relative_improvement": 0.03,
                "max_relative_spread": 0.1,
            },
        },
        "workload": {
            "model_revision": "synthetic-model",
            "dataset_revision": "synthetic-data",
            "tokenizer_revision": "synthetic-tokenizer",
            "semantics_hash": "synthetic-semantics",
            "batch_and_sequence": "synthetic-shape",
        },
        "measurement": {
            "boundary": "complete_optimizer_update",
            "warmup": 1,
            "repeats": 3,
            "profiler_enabled": False,
        },
        "arms": [
            {
                "id": "baseline",
                "code_revision": "same-code",
                "config_hash": "a" * 64,
                "environment_artifact": "baseline/environment.json",
                "environment": copy.deepcopy(environment),
                "raw_metrics": {
                    "unit": "tokens/s",
                    "samples": [100, 102, 101],
                    "constraint_metrics": {"peak_memory_bytes": 900},
                },
            },
            {
                "id": "candidate",
                "code_revision": "same-code",
                "config_hash": "b" * 64,
                "environment_artifact": "candidate/environment.json",
                "environment": copy.deepcopy(environment),
                "raw_metrics": {
                    "unit": "tokens/s",
                    "samples": [110, 112, 111],
                    "constraint_metrics": {"peak_memory_bytes": 950},
                },
            },
        ],
    }


def test_v2_accepts_same_code_with_different_config() -> None:
    result = validate(sample_v2())
    assert result["decision"] == "accepted"
    assert result["relative_improvement"] == pytest.approx(10 / 101)


def test_v2_supports_legal_zero_goodput() -> None:
    record = sample_v2()
    record["objective"]["metric"] = "goodput"
    record["objective"]["acceptance"] = {}
    for arm, samples in zip(record["arms"], ([0, 0, 0], [0, 1, 1]), strict=True):
        arm["raw_metrics"]["unit"] = "requests/s"
        arm["raw_metrics"]["samples"] = samples
    result = validate(record)
    assert result["baseline"]["median"] == 0
    assert result["decision"] == "accepted"


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -1, True])
def test_v2_rejects_invalid_samples(bad_value) -> None:
    record = sample_v2()
    record["arms"][1]["raw_metrics"]["samples"][1] = bad_value
    with pytest.raises(ValueError):
        validate(record)


def test_v2_rejects_wrong_unit() -> None:
    record = sample_v2()
    record["arms"][0]["raw_metrics"]["unit"] = "ms"
    with pytest.raises(ValueError, match="tokens/s"):
        validate(record)


def test_v2_rejects_missing_arm() -> None:
    record = sample_v2()
    record["arms"].pop()
    with pytest.raises(ValueError, match="exactly baseline and candidate"):
        validate(record)


def test_v2_rejects_identical_code_and_config() -> None:
    record = sample_v2()
    record["arms"][1]["config_hash"] = record["arms"][0]["config_hash"]
    with pytest.raises(ValueError, match="code_revision or config_hash"):
        validate(record)


def test_v2_rejects_topology_mismatch() -> None:
    record = sample_v2()
    record["arms"][1]["environment"]["topology"] = "different"
    with pytest.raises(ValueError, match="differ in topology"):
        validate(record)


def test_v2_rejects_sample_count_mismatch() -> None:
    record = sample_v2()
    record["arms"][1]["raw_metrics"]["samples"].append(113)
    with pytest.raises(ValueError, match="sample count"):
        validate(record)


def test_v2_rejects_failed_constraint() -> None:
    record = sample_v2()
    record["arms"][1]["raw_metrics"]["constraint_metrics"]["peak_memory_bytes"] = 1001
    assert validate(record)["decision"] == "rejected"


def test_v2_marks_noise_or_small_improvement_inconclusive() -> None:
    record = sample_v2()
    record["arms"][1]["raw_metrics"]["samples"] = [102, 103, 102]
    assert validate(record)["decision"] == "inconclusive"
    record["arms"][1]["raw_metrics"]["samples"] = [100, 112, 121]
    assert validate(record)["decision"] == "inconclusive"


def test_v2_requires_profiler_disabled() -> None:
    record = sample_v2()
    record["measurement"]["profiler_enabled"] = True
    with pytest.raises(ValueError, match="disable the profiler"):
        validate(record)


def test_oversized_sample_is_a_validation_error() -> None:
    record = sample()
    record["baseline"]["samples"][0] = 10**400
    with pytest.raises(ValueError, match="baseline"):
        validate(record)


def test_objective_metric_must_be_text() -> None:
    record = sample_v2()
    record["objective"]["metric"] = []
    with pytest.raises(ValueError, match="metric"):
        validate(record)


def test_large_finite_samples_keep_a_finite_median() -> None:
    record = sample()
    for arm in ("baseline", "candidate"):
        record[arm]["samples"] = [1e308, 1e308]
    result = validate(record)
    assert result["baseline"]["median"] == 1e308
    assert result["latency_speedup"] == 1


def test_timer_and_workflow_use_the_same_median_with_explicit_units() -> None:
    record = sample()
    record["unit"] = "ms"
    timings = [0.004, 0.001, 0.003, 0.002]
    record["baseline"]["samples"] = timings
    assert (
        median_latency_us(timings)
        == validate(record)["baseline"]["median"] * 1000
        == 2.5
    )
    assert median_latency_us([0.001]) == 1


@pytest.mark.parametrize(
    "samples", [[], [0], [-1], [1, float("nan"), 2], [float("inf")]]
)
def test_invalid_device_timings_are_not_reported(samples) -> None:
    with pytest.raises(ValueError, match="latency_ms"):
        median_latency_us(samples)


def test_bf16_gemm_reports_logical_work_and_single_pass_bytes() -> None:
    row = bf16_row("example", 10, 20, 30, 2)
    assert row == {
        "case": "example",
        "shape": "10x20x30",
        "us": 2,
        "tflops": 0.006,
        "gbps": 1.1,
    }
    assert bf16_row("example", 10, 20, 30, 2, slots=4) == {**row, "slots": 4}
    assert gemm_tflops(10, 20, 30 * 8, 2) == 8 * row["tflops"]


def test_common_stats_preserve_large_ratios_and_empty_windows():
    from autoresearch.common.stats import pct, ratio

    assert pct(1e308, 1e308) == 100
    assert pct(1, 0) == 0
    assert ratio(1, 0) is None


@pytest.mark.parametrize("quantile", [-0.1, 1.1, float("nan"), True])
def test_invalid_quantiles_are_rejected(quantile):
    from autoresearch.common.stats import linear_percentile

    with pytest.raises(ValueError, match="percentile"):
        linear_percentile([1, 2], quantile)


def replay_spec():
    return read_json(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/run-bounded-optimization-loop/templates/replay.json"
    )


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


def test_v2_requires_matching_latency_units():
    record = sample_v2()
    record["objective"].update(metric="latency", direction="minimize")
    for arm, unit in zip(record["arms"], ("ms", "s"), strict=True):
        arm["raw_metrics"]["unit"] = unit
    with pytest.raises(ValueError, match="same unit"):
        validate(record)


def test_v2_config_digest_case_does_not_create_a_candidate():
    record = sample_v2()
    record["arms"][1]["config_hash"] = record["arms"][0]["config_hash"].upper()
    with pytest.raises(ValueError, match="code_revision or config_hash"):
        validate(record)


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


def kernel_replay():
    spec = replay_spec()
    ev = spec["trials"][1]["evidence"]
    record = ev["benchmark"]
    record["objective"].update(metric="latency", direction="minimize")
    ev["checks"].update(
        numerics="passed", dispatch="passed", representative_shapes="passed"
    )
    for arm, samples in zip(
        record["arms"], [[99, 100, 101], [89, 90, 91]], strict=True
    ):
        arm["raw_metrics"].update(unit="ms", samples=samples)
    return spec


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


def kernel_case_replay():
    return read_json(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/optimize-kernel-end-to-end/templates/caller-replay.json"
    )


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
