"""Structured scenarios route to existing Skills without executing jobs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.workflow.scenario import route_scenario

ROOT = Path(__file__).resolve().parents[1]


def scenario(domain="training"):
    return {
        "scenario_id": "synthetic-scenario",
        "domain": domain,
        "objective": "synthetic objective",
        "hardware": "synthetic-hardware",
        "has_baseline": False,
        "symptoms": ["oom"],
        "budget": {
            "max_experiments": 3,
            "max_device_hours": 4,
            "max_wall_seconds": 3600,
        },
    }


def test_training_scenario_selects_memory_specialists_and_baseline() -> None:
    result = route_scenario(scenario())
    assert result["primary_workflow"] == "optimize-training-throughput"
    assert result["phases"]["specialists"] == [
        "manage-memory-lifetimes",
        "recompute-policy",
    ]
    assert result["next_action"] == "collect_matched_baseline"


def test_serving_and_rl_use_domain_specific_chains() -> None:
    serving = scenario("serving")
    serving.update(has_baseline=True, symptoms=["p99", "kv_pressure"])
    result = route_scenario(serving)
    assert result["phases"]["baseline"] == ["benchmark-serving"]
    assert result["phases"]["specialists"] == [
        "optimize-serving-scheduler",
        "optimize-kv-cache",
    ]
    rl = scenario("rl")
    rl["symptoms"] = ["rollout_bound"]
    assert route_scenario(rl)["phases"]["specialists"] == [
        "optimize-rl-rollout",
        "benchmark-serving",
    ]


def test_invalid_domain_symptom_is_rejected() -> None:
    with pytest.raises(ValueError, match="symptoms"):
        route_scenario(scenario("serving"))


def test_all_referenced_skills_exist() -> None:
    contracts = json.loads((ROOT / ".agents/local-skill-contracts.json").read_text())
    for domain, symptom in (
        ("training", "long_context"),
        ("serving", "low_goodput"),
        ("rl", "actor_bound"),
        ("moe", "dispatch_bound"),
        ("kernel", "ascend_port"),
    ):
        value = scenario(domain)
        value["symptoms"] = [symptom]
        result = route_scenario(value)
        referenced = {result["primary_workflow"]}
        for skills in result["phases"].values():
            referenced.update(skills)
        assert referenced <= set(contracts)


def test_scenario_cli_executes_from_repository_root(tmp_path: Path) -> None:
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario()))
    result = subprocess.run(
        [sys.executable, "-m", "autoresearch.workflow.scenario", str(path)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert (
        json.loads(result.stdout)["primary_workflow"] == "optimize-training-throughput"
    )


def test_config_invalid_scenario_requires_discovery_before_benchmark() -> None:
    value = scenario()
    value["symptoms"] = ["config_invalid"]
    result = route_scenario(value)
    assert result["phases"]["specialists"] == [
        "discover-training-system",
        "verify-training-semantics",
    ]
    assert result["next_action"] == "collect_matched_baseline"


@pytest.mark.parametrize(
    "limit",
    [0, float("inf"), float("nan"), 10**400],
    ids=["zero", "inf", "nan", "overflow"],
)
def test_scenario_rejects_invalid_budget(limit) -> None:
    value = scenario()
    value["budget"]["max_device_hours"] = limit
    with pytest.raises(ValueError, match="max_device_hours"):
        route_scenario(value)


@pytest.mark.parametrize(("field", "invalid"), [("domain", []), ("symptoms", [{}])])
def test_invalid_scenario_names_raise_validation_errors(field, invalid) -> None:
    value = scenario()
    value[field] = invalid
    with pytest.raises(ValueError, match=field):
        route_scenario(value)


@pytest.mark.parametrize(
    ("domain", "symptoms", "expected"),
    [
        (
            "training",
            ["low_mfu", "parallel_search", "model_onboarding"],
            ["onboard-model", "choose-parallel-layout"],
        ),
        ("serving", ["model_onboarding", "serving_sweep"], ["onboard-model"]),
        ("training", ["parallel_search"], ["choose-parallel-layout"]),
    ],
)
def test_preflight_routes_precede_baseline(domain, symptoms, expected):
    case = scenario(domain)
    case["symptoms"] = symptoms
    result = route_scenario(case)
    phases = result["phases"]
    assert phases["preflight"] == expected
    assert list(phases).index("preflight") < list(phases).index("baseline")
    assert not set(expected).intersection(phases["specialists"])
    assert result["next_action"].startswith(
        "check_model" if "model_onboarding" in symptoms else "screen_parallel"
    )
    if domain == "serving":
        assert "optimize-serving-scheduler" in phases["specialists"]
