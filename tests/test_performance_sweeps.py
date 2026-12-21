"""Use the public commands and the same synthetic templates shipped with Skills."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.common.json_io import read_json
from autoresearch.performance.onboarding import check_model
from autoresearch.performance.parallel import search_layouts
from autoresearch.performance.serving.sweep import screen_serving
from autoresearch.performance.updates import summarize_training_sweep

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
