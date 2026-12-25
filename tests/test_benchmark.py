"""Benchmark records reject ambiguous or invalid measurements."""

import copy
import json
import subprocess
import sys

import pytest
from workflow_samples import training_windows

from autoresearch.benchmarks.gemm import median_latency_us
from autoresearch.workflow.benchmark import validate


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


def test_raw_training_windows_recompute_both_arms_and_worst_peak():
    spec = training_windows()
    initial = copy.deepcopy(spec)
    report = validate(spec)
    assert spec == initial
    assert report["baseline"]["median"] == 100
    assert report["candidate"]["median"] == pytest.approx(100 / 0.9)
    assert report["decision"] == "accepted"
    receipt = report["evidence"]["candidate"][1]
    assert receipt["effective_tokens"] == 100 and receipt["peak_memory_bytes"] == 901
    assert len(receipt["log_sha256"]) == 64
    spec["arms"][0]["raw_metrics"]["windows"][0]["log"]["records"][0]["peak_bytes"] = (
        1001
    )
    assert validate(spec)["decision"] == "rejected"


def test_multi_update_window_preserves_work_and_rank_ownership():
    spec = training_windows()
    work = spec["measurement"]["evidence"]["updates"]
    work.append(work[0] | {"step": 11, "global_effective_tokens": 300})
    for arm in spec["arms"]:
        arm["environment"]["device_count"] = 2
        for window in arm["raw_metrics"]["windows"]:
            log = window["log"]
            log["world_size"] = 2
            first = log["records"][0]
            last = first | work[-1] | {"duration_ms": 2000}
            log["records"] = [
                last | {"rank": 1, "duration_ms": 3000},
                first,
                last,
                first | {"rank": 1, "duration_ms": 500},
            ]
    report = validate(spec)
    assert report["baseline"]["median"] == 400 / (1 + 3)
    assert report["baseline"]["count"] == 3
    assert report["evidence"]["baseline"][1]["wall_seconds"] == 4


@pytest.mark.parametrize(
    "fault",
    [
        "unit",
        "mix",
        "missing",
        "reused",
        "work",
        "device",
        "direction",
        "boundary",
        "steps",
        "untracked",
        "rank",
    ],
)
def test_windows_reject_invalid_or_unpaired_raw_data(fault):
    spec = training_windows()
    policy = spec["measurement"]["evidence"]
    raw = spec["arms"][1]["raw_metrics"]
    window = raw["windows"][0]
    if fault == "unit":
        raw["unit"] = "ms"
    elif fault == "mix":
        raw["samples"] = [200] * 3
    elif fault == "missing":
        raw["windows"].pop()
    elif fault == "reused":
        window["artifact_id"] = spec["arms"][0]["raw_metrics"]["windows"][0][
            "artifact_id"
        ]
    elif fault == "work":
        window["log"]["records"][0]["global_model_flops"] += 1
    elif fault == "device":
        for arm in spec["arms"]:
            arm["environment"]["device_count"] = 2
    elif fault == "direction":
        spec["objective"]["direction"] = "minimize"
    elif fault == "boundary":
        spec["measurement"]["boundary"] = "kernel"
    elif fault == "steps":
        policy["updates"].append(policy["updates"][0] | {"step": 11})
    elif fault == "untracked":
        del spec["measurement"]["evidence"]
    else:
        window["log"]["records"][0]["rank"] = True
    with pytest.raises(ValueError):
        validate(spec)


def test_window_cli_uses_published_template_and_rejects_mixed_samples(tmp_path):
    path = tmp_path / "benchmark.json"
    spec = training_windows()
    for valid in (True, False):
        if not valid:
            spec["arms"][0]["raw_metrics"]["samples"] = [1, 2, 3]
        path.write_text(json.dumps(spec), encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-m", "autoresearch.workflow.benchmark", str(path)],
            capture_output=True,
            text=True,
        )
        if valid:
            assert result.returncode == 0 and json.loads(result.stdout) == validate(
                spec
            )
        else:
            assert result.returncode == 1 and not result.stdout
            assert "raw_metrics" in result.stderr and "Traceback" not in result.stderr


def test_moe_raw_window_is_one_launch_with_independent_tail_gate():
    from workflow_samples import moe_windows

    record = moe_windows()
    result = validate(record)
    assert result["decision"] == "accepted"
    assert result["baseline"]["median"] == pytest.approx(1.98002)
    receipt = result["evidence"]["candidate"][0]
    assert receipt["slowest_ranks"] == [1]
    assert receipt["p999_ms"] == pytest.approx(1.499)
    assert receipt["wall_seconds"] == pytest.approx(0.0035)
    policy = record["measurement"]["evidence"]
    policy["max_p999_ms"] = 1.99
    assert validate(record)["decision"] == "rejected"
    del policy["max_p999_ms"]
    assert validate(record)["decision"] == "accepted"


@pytest.mark.parametrize(
    "fault",
    [
        "revision",
        "hash",
        "boundary",
        "warmup",
        "devices",
        "send",
        "routing",
        "host",
        "copy",
        "summary",
        "plan",
        "profile",
        "missing",
    ],
)
def test_moe_evidence_requires_matching_measurements(fault):
    from workflow_samples import moe_windows

    record = moe_windows()
    arm = record["arms"][1]
    measurement = record["measurement"]
    windows = arm["raw_metrics"]["windows"]
    result = windows[1]["log"]["result"]
    if fault == "revision":
        arm["code_revision"] = "unrelated"
    elif fault == "hash":
        arm["config_hash"] = "c" * 64
    elif fault == "boundary":
        measurement["boundary"] = "complete_optimizer_update"
    elif fault == "warmup":
        measurement["warmup"] = 2
    elif fault == "devices":
        arm["environment"]["device_count"] = 4
    elif fault == "send":
        measurement["evidence"]["send"] = [[2, 2], [2, 2]]
    elif fault == "routing":
        measurement["evidence"]["routing"] = "rotate"
    elif fault == "host":
        result["ranks"][1]["host"] = "different"
    elif fault == "copy":
        windows[1]["log"] = windows[0]["log"]
    elif fault == "summary":
        result["performance"]["step_ms"][0] = 0.1
    elif fault == "plan":
        result["mode"] = "plan"
    elif fault == "profile":
        result["phase"] = "collect"
    else:
        del windows[1]["log"]["config"]["moe"]
    with pytest.raises(ValueError):
        validate(record)


def test_microbenchmark_binding_preserves_caller_verdict_without_numpy(tmp_path):
    from pathlib import Path

    from workflow_samples import training_windows

    root = Path(__file__).resolve().parents[1]
    folder = root / ".agents/skills/kernel-microbenchmark/templates"
    record = training_windows()
    source = tmp_path / "benchmark.json"
    command = [sys.executable, "-S", "-m", "autoresearch.workflow.benchmark", source]
    for peak, decision in [(900, "accepted"), (1001, "rejected")]:
        record["arms"][1]["raw_metrics"]["windows"][0]["log"]["records"][0][
            "peak_bytes"
        ] = peak
        source.write_text(json.dumps(record))
        plain = json.loads(subprocess.check_output(command, cwd=root))
        summary = json.loads(
            subprocess.check_output(
                [*command, "--microbenchmark", folder / "binding.json"], cwd=root
            )
        )
        review = summary.pop("microbenchmark")
        assert summary == plain and summary["decision"] == decision
        assert review["scope"] == "device_microbenchmark_only"
        assert review["comparisons"][0]["median_speedup"] == 2


@pytest.mark.parametrize(
    "fault",
    [
        "arm",
        "env",
        "digest",
        "task",
        "boundary",
        "workload",
        "case",
        "repeat",
        "evidence",
        "unmatched",
        "file",
        "typed",
        "version",
    ],
)
def test_microbenchmark_binding_rejects_unrelated_or_reused_inputs(tmp_path, fault):
    from pathlib import Path

    from workflow_samples import training_windows

    from autoresearch.common.json_io import json_fingerprint
    from autoresearch.workflow.microbenchmark_review import review_microbenchmark

    folder = (
        Path(__file__).resolve().parents[1]
        / ".agents/skills/kernel-microbenchmark/templates"
    )
    record = training_windows()
    summary = validate(record)
    binding = json.loads((folder / "binding.json").read_text())
    for arm in binding["arms"]:
        arm["path"] = str(folder / arm["path"])
    arm = binding["arms"][1]
    if fault == "arm":
        arm["config_hash"] = "f" * 64
    elif fault == "env":
        arm["environment"]["topology"] = "other"
    elif fault == "digest":
        arm["raw_sha256"] = "0" * 64
    elif fault == "task":
        binding["task_id"] = "other"
    elif fault == "boundary":
        binding["boundary"] = "moe_forward"
    elif fault == "workload":
        binding["workload"]["model_revision"] = "other"
    elif fault == "case":
        binding["case_ids"] = ["other"]
    elif fault == "repeat":
        arm["artifact_id"] = binding["arms"][0]["artifact_id"]
    elif fault == "evidence":
        arm["artifact_id"] = summary["evidence"]["baseline"][0]["artifact_id"]
    elif fault == "unmatched":
        arm["arm_id"] = "baseline"
    elif fault == "file":
        for row in binding["arms"]:
            raw = json.loads(Path(row["path"]).read_text())
            raw["environment"]["framework"] = "other"
            path = tmp_path / (row["arm_id"] + ".json")
            path.write_text(json.dumps(raw))
            row.update(path=str(path), raw_sha256=json_fingerprint(raw))
    elif fault == "typed":
        binding["version"] = True
    else:
        summary["version"] = 1
    path = tmp_path / "binding.json"
    path.write_text(json.dumps(binding))
    with pytest.raises(ValueError):
        review_microbenchmark(record, summary, path)


def test_gemm_binding_rejects_relabelled_environment_artifacts(tmp_path):
    from pathlib import Path

    from workflow_samples import training_windows

    from autoresearch.workflow.microbenchmark_review import review_microbenchmark

    folder = (
        Path(__file__).resolve().parents[1]
        / ".agents/skills/kernel-microbenchmark/templates"
    )
    record = training_windows()
    record["arms"][0]["environment_artifact"] = "baseline/gemm.json"
    with pytest.raises(ValueError, match="Duplicate"):
        review_microbenchmark(record, validate(record), folder / "binding.json")


@pytest.mark.parametrize("scope", ["root", "objective"])
def test_v2_does_not_ignore_misplaced_acceptance(scope):
    report = sample_v2()
    obj = report["objective"]
    limits = obj.pop("acceptance")
    limits["minimum_relative_improvement"] = 0.5
    (report if scope == "root" else obj)["acceptence"] = limits
    with pytest.raises(ValueError, match="acceptence"):
        validate(report)


@pytest.mark.parametrize("version", [1, 2])
def test_whitespace_cannot_create_a_distinct_revision(version):
    if version == 1:
        report = sample()
        report["candidate"]["revision"] = report["baseline"]["revision"] + "\n"
    else:
        report = sample_v2()
        baseline, candidate = report["arms"]
        candidate.update(
            code_revision=" same-code", config_hash=baseline["config_hash"]
        )
    with pytest.raises(ValueError, match="revision"):
        validate(report)


@pytest.mark.parametrize("arm_index", [0, 1])
def test_window_cannot_reuse_an_environment_id(arm_index):
    report = training_windows()
    report["arms"][arm_index]["environment_artifact"] = report["arms"][1 - arm_index][
        "raw_metrics"
    ]["windows"][0]["artifact_id"]
    with pytest.raises(ValueError, match="Duplicate"):
        validate(report)


@pytest.mark.parametrize(
    ("samples", "threshold", "decision"),
    [
        ([1.1] * 3, 0.1, "inconclusive"),
        ([1.1] * 3, 0.09999999999999999, "accepted"),
        ([1.14, 1.2, 1.26], 0.1, "accepted"),
    ],
)
def test_decimal_thresholds_are_strict_for_gain_and_inclusive_for_spread(
    samples, threshold, decision
):
    report = sample_v2()
    report["objective"]["acceptance"]["minimum_relative_improvement"] = threshold
    report["arms"][0]["raw_metrics"]["samples"] = [1] * 3
    report["arms"][1]["raw_metrics"]["samples"] = samples
    assert validate(report)["decision"] == decision


def test_even_decimal_median_does_not_clear_strict_threshold_by_rounding():
    report = sample_v2()
    report["measurement"]["repeats"] = 4
    report["objective"]["acceptance"] = {"minimum_relative_improvement": 0.2}
    report["arms"][0]["raw_metrics"]["samples"] = [1] * 4
    report["arms"][1]["raw_metrics"]["samples"] = [1.1, 1.1, 1.3, 1.3]
    assert validate(report)["decision"] == "inconclusive"


def test_log_relabelled_in_one_comparison_is_visible_for_review():
    record = training_windows()
    windows = record["arms"][1]["raw_metrics"]["windows"]
    windows[1]["log"] = copy.deepcopy(windows[0]["log"])
    receipts = validate(record)["evidence"]["candidate"]
    assert "same_log_as" not in receipts[0]
    assert receipts[1]["same_log_as"] == windows[0]["artifact_id"]
