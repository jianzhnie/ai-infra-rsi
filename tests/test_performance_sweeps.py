"""Use the public commands and the same synthetic templates shipped with Skills."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.common.json_io import read_json
from autoresearch.performance.layouts.hyperparallel_plan import plan_layouts
from autoresearch.performance.layouts.search import search_layouts
from autoresearch.performance.log_adapters import (
    audit_vllm,
    read_progress,
    serving_log,
    training_log,
)
from autoresearch.performance.model_preflight import check_model
from autoresearch.performance.serving.sweep import screen_serving
from autoresearch.performance.training_sweep import summarize_training_sweep

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".agents/skills"
MODEL = SKILLS / "onboard-model/templates"


def template(name):
    (path,) = SKILLS.glob(f"*/templates/{name}.json")
    return path


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("parallel-search", "candidates"),
        ("parallel-plan", "plans"),
        ("training-log", "updates"),
        ("serving-log", "requests"),
        ("training-sweep", "runs"),
        ("serving-sweep", "configs"),
        ("model-preflight", "runtime_checks"),
    ],
)
def test_cli_examples(command, expected):
    args = [
        sys.executable,
        "-m",
        "autoresearch.performance",
        command,
        str(template(command)),
    ]
    if command == "model-preflight":
        args += [
            "--config",
            str(MODEL / "config.json"),
            "--index",
            str(MODEL / "model.safetensors.index.json"),
        ]
    output = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=True)
    assert json.loads(output.stdout)[expected]


def one_layout():
    spec = read_json(template("parallel-search"))
    spec["axes"] = {
        "tp": [1],
        "pp": [4],
        "cp": [1],
        "dp_replicate": [1],
        "ep": [32],
        "etp": [1],
        "mbs": [1],
    }
    return spec


def test_stage_mesh_micro_batches_and_cross_node():
    (layout,) = search_layouts(one_layout())["candidates"]
    assert layout["dp"] == layout["dp_shard"] == 32
    assert layout["groups_in_expert_pool"] == 1
    assert layout["micro_batches_per_update"] == 4
    assert layout["ideal_flush_bubble_fraction"] == pytest.approx(3 / 7)
    assert layout["necessarily_cross_node"] == ["ep"]


def test_search_counts_and_conservation():
    spec = read_json(template("parallel-search"))
    result = search_layouts(spec)
    assert result["examined"] == 144
    assert result["candidate_count"] == 114
    assert sum(result["rejected_by_first_reason"].values()) == 30
    for row in result["candidates"]:
        assert row["tp"] * row["cp"] * row["dp"] * row["pp"] == 128
        assert row["mbs"] * row["dp"] * row["micro_batches_per_update"] == 128
        assert row["ep"] * row["etp"] * row["groups_in_expert_pool"] * row["pp"] == 128


def test_shard_cp_tp_excludes_replicas_and_can_borrow_cp_ranks():
    spec = one_layout()
    spec["axes"].update(cp=[2], dp_replicate=[1, 2])
    spec["expert_mesh"] = "shard_cp_tp"
    (layout,) = search_layouts(spec)["candidates"]
    assert layout["dp_replicate"] == 1 and layout["dp"] == 16
    spec["expert_mesh"] = "dp"
    assert search_layouts(spec)["status"] == "no_candidate"


def test_ep128_not_in_64_rank_stage():
    spec = one_layout()
    spec.update(world_size=256, global_batch_size=8)
    spec["axes"].update(cp=[32], ep=[128])
    result = search_layouts(spec)
    assert result["rejected_by_first_reason"] == {"expert_group_does_not_fit": 1}
    assert not result["candidates"]


def test_dense_placement_and_alignment():
    spec = one_layout()
    spec.update(num_experts=0, sequence_length=10, cp_alignment=2)
    spec["axes"].update(cp=[1, 2], ep=[1, 2])
    result = search_layouts(spec)
    assert result["rejected_by_first_reason"] == {
        "dense_model": 1,
        "sequence_alignment": 2,
    }
    assert result["candidates"][0]["expert_pool_ranks"] is None


@pytest.mark.parametrize("bad", [[], [1, 1], [0], [True], [1.5], ["1"]])
def test_invalid_axes(bad):
    spec = one_layout()
    spec["axes"]["tp"] = bad
    with pytest.raises(ValueError):
        search_layouts(spec)


def test_grid_limit_before_product():
    spec = one_layout()
    spec["axes"].update(tp=list(range(1, 501)), pp=list(range(1, 501)))
    with pytest.raises(ValueError, match="Split"):
        search_layouts(spec)


def test_full_update_wall_time_and_retest_priority():
    result = summarize_training_sweep(read_json(template("training-sweep")))
    baseline = result["runs"][0]
    assert baseline["utilization"]["wall_seconds"] == 7
    assert baseline["utilization"]["mfu"] == pytest.approx(4 / 7)
    assert baseline["utilization"][
        "effective_tokens_per_second_per_device"
    ] == pytest.approx(400 / 14)
    assert baseline["slowest_rank_ids_seen"] == [0, 1]
    assert result["retest_order"] == ["candidate", "baseline"]


def test_unknown_semantics_and_peak_memory_block_retest():
    spec = read_json(template("training-sweep"))
    spec["memory_limit_gib"] = 48
    spec["runs"][0]["semantics"] = "unknown"
    result = summarize_training_sweep(spec)
    assert result["retest_order"] == []
    assert result["runs"][0]["blocked_by"] == ["semantics_unknown"]
    assert result["runs"][1]["blocked_by"] == ["memory_limit"]


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("effective_tokens", 101),
        ("effective_tokens", True),
        ("theoretical_model_flops", 3000),
        ("rank_seconds", [1]),
        ("rank_seconds", [float("inf"), 2]),
        ("update_id", "s2"),
    ],
)
def test_training_replay_rejects_mismatch(field, invalid):
    spec = read_json(template("training-sweep"))
    spec["runs"][1]["updates"][0][field] = invalid
    with pytest.raises(ValueError):
        summarize_training_sweep(spec)


def test_audit_impossible_mfu():
    spec = read_json(template("training-sweep"))
    spec["device_peak_flops_per_second"] = [1, 1]
    result = summarize_training_sweep(spec)
    assert result["retest_order"] == []
    assert result["runs"][0]["blocked_by"] == ["audit_flops_or_peak"]


def test_high_target_goodput_cannot_hide_a_timeout_elsewhere():
    spec = read_json(template("serving-sweep"))
    result = screen_serving(spec)
    assert result["configs"][1]["target_goodput_rps"] == 2
    assert result["configs"][1]["blocked_by"] == ["failure_ratio@1.0"]
    assert result["retest_order"] == ["baseline"]
    spec["max_failure_ratio"] = 0.5
    spec["configs"][0]["points"].reverse()
    assert screen_serving(spec)["retest_order"] == ["candidate", "baseline"]
    spec["configs"][1]["quality"] = "unknown"
    assert screen_serving(spec)["retest_order"] == ["baseline"]


def test_no_eligible_config():
    spec = read_json(template("serving-sweep"))
    spec["min_attainment"] = 1
    assert screen_serving(spec)["retest_order"] == []


@pytest.mark.parametrize(
    "fault", ["request", "point", "target", "slo", "threshold", "rate", "quality"]
)
def test_serving_rejects_mismatched_or_invalid_loads(fault):
    spec = read_json(template("serving-sweep"))
    point = spec["configs"][1]["points"][0]
    if fault == "request":
        point["requests"][0]["request_id"] = "extra"
    elif fault == "point":
        point["replay_id"] = "different"
    elif fault == "target":
        spec["target_rps"] = 3
    elif fault == "slo":
        spec["slo"] = dict.fromkeys(spec["slo"])
    elif fault == "threshold":
        spec["max_failure_ratio"] = 1.1
    elif fault == "rate":
        point["arrival_rate_rps"] = 2
    else:
        spec["configs"][1]["quality"] = True
    with pytest.raises(ValueError):
        screen_serving(spec)


def model_inputs():
    return [
        read_json(MODEL / name)
        for name in (
            "model-preflight.json",
            "config.json",
            "model.safetensors.index.json",
        )
    ]


def test_fused_mapping_and_runtime_checks_are_separate():
    spec, config, index = model_inputs()
    result = check_model(spec, config, index)
    assert result["status"] == "ready_for_runtime_checks"
    assert result["same_name_keys"] == 1
    assert set(result["runtime_checks"].values()) == {"not_run"}
    assert "prefill_decode_cache" in result["runtime_checks"]
    spec["mode"] = "training"
    assert "optimizer_update" in check_model(spec, config, index)["runtime_checks"]


def test_preflight_reports_all_gaps():
    spec, config, index = model_inputs()
    config.update(hidden_size=True, architectures=["Other"])
    index["weight_map"]["unused"] = index["weight_map"].pop("k.weight")
    spec["target_keys"][1] = "other.weight"
    result = check_model(spec, config, index)
    assert result["status"] == "blocked"
    assert result["gaps"] == {
        "config_mismatches": ["architectures", "hidden_size"],
        "missing_sources": ["k.weight"],
        "unmapped_sources": ["unused"],
        "missing_targets": ["other.weight"],
        "unexpected_targets": ["qkv.weight"],
    }


def test_unchanged_names_need_no_explicit_mapping():
    spec, config, index = model_inputs()
    spec.update(mappings=[], target_keys=list(index["weight_map"]))
    assert check_model(spec, config, index)["same_name_keys"] == 4


@pytest.mark.parametrize("target", ["qkv.weight", "other.weight"])
def test_duplicate_targets_or_consumed_keys(target):
    spec, config, index = model_inputs()
    spec["mappings"].append({"target": target, "sources": ["q.weight"]})
    with pytest.raises(ValueError):
        check_model(spec, config, index)


def test_plan_hsdp_and_orthogonal_expert_groups():

    spec = read_json(template("parallel-plan"))
    result = plan_layouts(spec)
    plan = result["plans"][0]
    assert plan["config"]["fsdp_config"] == {"dp_shard_size": 2, "edp_shard_size": 2}
    assert plan["groups"]["cp"] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert plan["groups"]["pp"] == [[0, 4], [1, 5], [2, 6], [3, 7]]
    assert plan["groups"]["fsdp_replicate"] == [[0, 2], [1, 3], [4, 6], [5, 7]]
    assert plan["cross_node_groups"]["pp"] == 4
    assert plan["memory_gib"]["dense_state"] == 4
    assert plan["memory_gib"]["expert_state"] == 2
    assert plan["status"] == "requires_parser_and_groups"


def test_auto_divisors_and_rank_permutations():
    spec = read_json(template("parallel-plan"))
    result = plan_layouts(spec)
    assert [p["layout"]["mbs"] for p in result["plans"]] == [1, 2]
    assert result["rejected_by_first_reason"] == {
        "non_integral_micro_batches": 1,
        "memory_budget": 2,
    }
    spec["topology"]["rank_nodes"] = ["A", "B"] * 4
    result = plan_layouts(spec)
    assert result["status"] == "no_candidate"
    assert result["rejected_by_first_reason"]["nonlocal_group"] == 2
    spec["topology"]["require_local"] = []
    plan = plan_layouts(spec)["plans"][0]
    assert plan["cross_node_groups"]["ep"] == 4
    assert plan["cross_node_groups"]["pp"] == 0
    for partition in plan["groups"].values():
        assert sorted(rank for group in partition for rank in group) == list(range(8))


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("layers", 7, "uneven_pipeline_layers"),
        ("sequence_lengths", [4095], "variable_length_alignment"),
        ("edp_shard_size", 3, "edp_shard_mismatch"),
        ("sequence_parallel", True, "sequence_parallel_requires_tp"),
    ],
)
def test_framework_rejections(field, value, reason):
    spec = read_json(template("parallel-plan"))
    spec["model"][field] = value
    report = plan_layouts(spec)
    assert not report["plans"]
    assert report["rejected_by_first_reason"][reason] == 4


def test_parser_evidence_is_bound_to_inputs_and_rank_order():
    spec = read_json(template("parallel-plan"))
    plan = plan_layouts(spec)["plans"][0]
    evidence = {key: plan[key] for key in ("input_sha256", "config", "groups")}
    evidence.update(revision=spec["revision"], parser_accepted=True)
    first, second = plan_layouts(spec, evidence)["plans"]
    assert first["status"] == "parser_and_groups_matched"
    assert second["status"] == "requires_parser_and_groups"
    with pytest.raises(ValueError, match="acceptance"):
        plan_layouts(spec, evidence | {"parser_accepted": 1})
    with pytest.raises(ValueError, match="acceptance"):
        plan_layouts(spec | {"limit": 1}, evidence)
    evidence["groups"]["ep"][0].reverse()
    with pytest.raises(ValueError, match="rank groups"):
        plan_layouts(spec, evidence)


def test_structured_log_units_and_global_ownership():
    spec = read_json(template("training-log"))
    run = training_log(spec)
    assert run["updates"][0]["rank_seconds"] == [0.2, 0.25]
    assert run["updates"][0]["max_rank_memory_gib"] == 2
    assert run["wall_seconds"] == 0.25 and run["effective_tokens"] == 512
    rows = spec["records"]
    with pytest.raises(ValueError, match="Missing rank"):
        training_log(spec | {"records": rows[:1]})
    with pytest.raises(ValueError, match="duplicate rank"):
        training_log(spec | {"records": rows * 2})
    rows[0]["global_effective_tokens"] = 1
    with pytest.raises(ValueError, match="Inconsistent"):
        training_log(spec)
    rows[0]["duration_seconds"] = rows[0].pop("duration_ms")
    with pytest.raises(ValueError, match="fields"):
        training_log(spec)


def test_request_export_keeps_timeouts():
    spec = read_json(template("serving-log"))
    result = serving_log(spec)
    assert result["output_tokens"] == 4 and result["failed_or_timeout_requests"] == 1
    assert result["requests"][0]["ttft_ms"] == 50
    assert result["requests"][0]["latency_ms"] == 200
    spec["records"][1]["latency_seconds"] = 0.3
    with pytest.raises(ValueError, match="null"):
        serving_log(spec)


def test_generate_all_axes_and_keep_bounded_shortlist():
    spec = read_json(template("parallel-plan"))
    spec["search"]["axes"] = dict.fromkeys(spec["search"]["axes"], "auto")
    spec["limit"] = 2
    report = plan_layouts(spec)
    assert report["candidate_count"] > len(report["plans"]) == 2
    assert report["examined"] == report["candidate_count"] + sum(
        report["rejected_by_first_reason"].values()
    )
    for plan in report["plans"]:
        row = plan["layout"]
        assert row["mbs"] * row["dp"] * row["micro_batches_per_update"] == 16
        assert plan["memory_gib"]["headroom"] >= 0
        assert (
            plan["config"]["fsdp_config"]["dp_shard_size"] * row["dp_replicate"]
            == row["dp"] * row["cp"]
        )
    with pytest.raises(ValueError, match="limit"):
        plan_layouts(spec | {"limit": 4097})


def test_profile_and_topology_are_explicit():
    spec = read_json(template("parallel-plan"))
    with pytest.raises(ValueError, match="revision"):
        plan_layouts(spec | {"revision": "main"})
    spec["topology"]["rank_nodes"][0] = "B"
    with pytest.raises(ValueError, match="uniform"):
        plan_layouts(spec)


def test_parser_rejects_changed_config_and_null_evidence(tmp_path):
    spec = read_json(template("parallel-plan"))
    plan = plan_layouts(spec)["plans"][0]
    plan["config"]["training"]["micro_batch_size"] = 99
    evidence = {k: plan[k] for k in ("input_sha256", "groups", "config")}
    evidence.update(parser_accepted=True, revision=spec["revision"])
    path = tmp_path / "evidence.json"
    for value, message in (
        (None, "evidence object"),
        (evidence, "matching exported config"),
    ):
        path.write_text(json.dumps(value), encoding="utf-8")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "autoresearch.performance",
                "parallel-plan",
                str(template("parallel-plan")),
                "--evidence",
                str(path),
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        assert result.returncode == 1 and message in result.stderr


def test_tp_pp_and_expert_mesh_use_independent_strides():
    spec = read_json(template("parallel-plan"))
    spec["search"]["axes"].update(tp=[2], dp_replicate=[1], mbs=[1])
    spec["model"]["sequence_parallel"] = True
    plan = plan_layouts(spec)["plans"][0]
    assert plan["groups"]["tp"] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert plan["groups"]["cp"] == [[0, 2], [1, 3], [4, 6], [5, 7]]
    assert plan["groups"]["edp_shard"] == plan["groups"]["cp"]
    spec["model"]["kv_heads"] = 1
    assert plan_layouts(spec)["rejected_by_first_reason"] == {"uneven_kv_heads": 1}


def test_hyperparallel_console_crosscheck():
    line = (
        "Training: 1 | step=4 data/step_tokens=128 performance/step_time=0.5 "
        "performance/tokens_per_second=256 training/total_loss=2 training/grad_norm=0 "
        "memory/device_max_allocated_gb=1 memory/device_max_reserved_gb=2"
    )
    result = read_progress(["header", line])
    assert result["tokens_per_second"] == 256
    with pytest.raises(ValueError, match="step"):
        read_progress([line, line])
    with pytest.raises(ValueError, match="throughput"):
        read_progress([line.replace("=256", "=25")])


def test_vllm_detail_summary_and_redaction():
    record = {
        "completed": 1,
        "total_output_tokens": 2,
        "duration": 2.0,
        "output_lens": [2, 0],
        "ttfts": [0.05, 0.0],
        "itls": [[0.1], []],
        "errors": ["", "private"],
        "generated_texts": ["private", ""],
    }
    result = audit_vllm(record)
    assert result["mean_ttft_ms"] == 50
    assert result["failed"] == 1 and result["output_tokens_per_second"] == 1
    assert "private" not in json.dumps(result)
    with pytest.raises(ValueError, match="counts"):
        audit_vllm(record | {"errors": [""]})
    with pytest.raises(ValueError, match="disagree"):
        audit_vllm(record | {"total_output_tokens": 3})


def test_native_parser_bounds_before_optional_import(tmp_path):
    from autoresearch.performance.layouts.parser_check import check_parser

    with pytest.raises(ValueError, match="index"):
        check_parser(read_json(template("parallel-plan")), tmp_path / "missing.yaml", 2)


def test_observed_mesh_must_match_parsed_placement_and_yaml():
    from autoresearch.performance.layouts.parser_check import verify_groups

    spec = read_json(template("parallel-plan"))
    plan = plan_layouts(spec)["plans"][0]
    common = {
        "revision": spec["revision"],
        "input_sha256": plan["input_sha256"],
        "config": plan["config"],
        "yaml_sha256": "a" * 64,
    }
    receipt = {**common, "parser_accepted": True}
    observed = {**common, "groups": plan["groups"]}
    assert verify_groups(spec, receipt, observed) == "matched"
    with pytest.raises(ValueError, match="receipt"):
        verify_groups(spec, receipt, observed | {"yaml_sha256": "b" * 64})
    observed["groups"]["dp"][0].reverse()
    with pytest.raises(ValueError, match="rank groups"):
        verify_groups(spec, receipt, observed)


def test_serving_log_accepts_zero_ttft_like_native_requests():
    spec = read_json(template("serving-log"))
    spec["records"][0]["ttft_seconds"] = 0
    assert serving_log(spec)["requests"][0]["ttft_ms"] == 0


def test_plan_rejects_overflow_in_memory_estimate():
    spec = read_json(template("parallel-plan"))
    spec["memory"].update(workspace_gib=1e308, reserve_gib=1e308)
    with pytest.raises(ValueError, match="memory estimate"):
        plan_layouts(spec)


def test_rank_log_requires_contiguous_steps_and_exact_global_work():
    spec = read_json(template("training-log"))
    rows = spec["records"]
    later = [row | {"step": row["step"] + 2} for row in rows]
    with pytest.raises(ValueError, match="Missing step"):
        training_log(spec | {"records": later + rows})
    for i, row in enumerate(rows):
        row["global_model_flops"] = 2**53 + i
    with pytest.raises(ValueError, match="Inconsistent"):
        training_log(spec)


def test_training_sweep_audits_individual_steps_before_ranking():
    spec = read_json(template("training-sweep"))
    spec["runs"][1]["updates"][0]["rank_seconds"] = [0.5, 0.8]
    report = summarize_training_sweep(spec)
    run = report["runs"][1]
    assert run["utilization"]["mfu"] < 1
    assert report["retest_order"] == ["baseline"]
    assert run["implausible_update_ids"] == ["s1"]


def test_drained_request_window_cannot_be_shorter_than_one_completion():
    spec = read_json(template("serving-log"))
    with pytest.raises(ValueError, match="window"):
        serving_log(spec | {"window_seconds": 0.19})
    sweep = read_json(template("serving-sweep"))
    sweep["configs"][0]["points"][0]["window_seconds"] = 0.001
    with pytest.raises(ValueError, match="window"):
        screen_serving(sweep)


def test_sweep_preserves_integer_counts_and_timeout_breakdown():
    point = screen_serving(read_json(template("serving-sweep")))["configs"][1][
        "points"
    ][0]
    assert point["passed_requests"] == 1
    assert point["timeout_requests"] == 1
    assert point["failed_requests"] == 0
    assert point["attainment"] == 0.5


def test_detailed_export_rejects_ttft_after_benchmark_end():
    with pytest.raises(ValueError, match="duration"):
        audit_vllm(
            {
                "duration": 1,
                "completed": 1,
                "total_output_tokens": 1,
                "ttfts": [1.01],
                "itls": [[]],
                "output_lens": [1],
                "errors": [""],
            }
        )


def test_dense_plan_and_cli_do_not_invent_an_expert_mesh(tmp_path):
    spec = read_json(template("parallel-plan"))
    spec["search"]["num_experts"] = 0
    spec["search"]["axes"].update(ep=[1], mbs=[1])
    spec["memory"]["expert_params"] = 0
    spec["topology"].update(rank_nodes=["A", "B"] * 4, require_local=["edp_shard"])
    arithmetic = search_layouts(spec["search"])["candidates"][0]
    assert arithmetic["groups_in_expert_pool"] is None
    plan = plan_layouts(spec)["plans"][0]
    assert plan["layout"] == arithmetic
    assert plan["memory_gib"]["expert_state"] == 0
    assert plan["memory_gib"]["required"] == 8
    for axis in ("ep", "edp_replicate", "edp_shard"):
        assert plan["groups"][axis] == []
        assert plan["cross_node_groups"][axis] == 0
    assert plan["cross_node_groups"]["cp"] == 4
    source = tmp_path / "dense.json"
    source.write_text(json.dumps(spec))
    result = subprocess.check_output(
        [
            sys.executable,
            "-S",
            "-m",
            "autoresearch.performance",
            "parallel-plan",
            str(source),
        ]
    )
    assert json.loads(result)["plans"] == [plan]
    # The pinned resolver still checks stage divisibility for EP=1.
    spec["model"]["edp_shard_size"] = 3
    assert plan_layouts(spec)["rejected_by_first_reason"] == {"edp_shard_mismatch": 1}


def test_moe_without_ep_cannot_claim_expert_shard_savings_or_groups():
    spec = read_json(template("parallel-plan"))
    spec["search"]["axes"].update(ep=[1], mbs=[1])
    assert plan_layouts(spec)["rejected_by_first_reason"] == {"memory_budget": 1}
    spec["memory"]["capacity_gib"] = 16
    plan = plan_layouts(spec)["plans"][0]
    assert plan["memory_gib"]["expert_state"] == 8
    assert plan["memory_gib"]["headroom"] == 0
    assert plan["groups"]["ep"] == []
    observed = {key: plan[key] for key in ("config", "groups", "input_sha256")}
    observed.update(revision=spec["revision"], parser_accepted=True)
    assert (
        plan_layouts(spec, observed)["plans"][0]["status"]
        == "parser_and_groups_matched"
    )
    observed["groups"]["ep"] = [[r] for r in range(8)]
    with pytest.raises(ValueError, match="rank groups"):
        plan_layouts(spec, observed)


def test_rank_node_identifiers_do_not_hide_padding():
    spec = read_json(template("parallel-plan"))
    spec["topology"]["rank_nodes"] = ["A"] * 4 + ["A "] * 4
    with pytest.raises(ValueError, match="node"):
        plan_layouts(spec)


@pytest.mark.parametrize("corrupt", ["bad_yaml", "wrong_type", "missing_field"])
def test_group_check_requires_a_valid_typed_parser_receipt(corrupt):
    from autoresearch.performance.layouts.parser_check import verify_groups

    spec = read_json(template("parallel-plan"))
    plan = plan_layouts(spec)["plans"][0]
    observed = {key: plan[key] for key in ("config", "groups", "input_sha256")}
    observed.update(
        revision=spec["revision"],
        yaml_sha256=None if corrupt == "bad_yaml" else "a" * 64,
    )
    receipt = {k: v for k, v in observed.items() if k != "groups"}
    receipt["parser_accepted"] = True
    if corrupt == "wrong_type":
        receipt["config"] = json.loads(json.dumps(plan["config"]))
        receipt["config"]["accelerator"]["tp_size"] = True
    if corrupt == "missing_field":
        del receipt["parser_accepted"]
    with pytest.raises(ValueError, match="receipt"):
        verify_groups(spec, receipt, observed)
