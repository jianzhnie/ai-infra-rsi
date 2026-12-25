"""Structured scenarios route to existing Skills without executing jobs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.workflow.scenario import DOMAIN_SYMPTOMS, WORKFLOWS, route_scenario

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
    assert result["phases"]["specialists"] == ["manage-memory-lifetimes"]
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
        "benchmark-serving",
    ]


def test_invalid_domain_symptom_is_rejected() -> None:
    with pytest.raises(ValueError, match="symptoms"):
        route_scenario(scenario("serving"))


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
    assert result["phases"]["preflight"] == [
        "discover-training-system",
        "verify-training-semantics",
    ]
    assert result["next_action"] == "validate_configuration_before_benchmark"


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
@pytest.mark.parametrize("has_baseline", [False, True])
def test_preflight_routes_precede_baseline(domain, symptoms, expected, has_baseline):
    case = scenario(domain)
    case["has_baseline"] = has_baseline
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


def test_every_supported_route_has_unique_live_skills():
    assert DOMAIN_SYMPTOMS.keys() == WORKFLOWS.keys()
    contracts = json.loads((ROOT / ".agents/local-skill-contracts.json").read_text())
    for domain, symptoms in DOMAIN_SYMPTOMS.items():
        for selected in [[s] for s in sorted(symptoms)] + [sorted(symptoms)]:
            case = scenario(domain)
            case["symptoms"] = selected
            result = route_scenario(case)
            names = [result["primary_workflow"]]
            for phase in result["phases"].values():
                names.extend(phase)
            assert len(names) == len(set(names)), (domain, selected, names)
            assert set(names) <= contracts.keys()
            assert contracts[result["primary_workflow"]]["kind"] == "workflow"


def test_host_bound_distinguishes_request_scheduling_from_training_input():
    for domain, expected in [
        ("training", "optimize-data-path"),
        ("serving", "optimize-serving-scheduler"),
    ]:
        case = scenario(domain)
        case["symptoms"] = ["host_bound"]
        assert route_scenario(case)["phases"]["specialists"] == [
            expected,
            "optimize-graph-execution",
        ]


def test_documented_symptoms_match_router():
    text = (ROOT / "docs/skills.md").read_text()
    for domain, symptoms in DOMAIN_SYMPTOMS.items():
        row = next(
            line for line in text.splitlines() if line.startswith(f"| {domain} |")
        )
        assert set(row.split("|")[2].strip().split("、")) == set(symptoms)


def test_combined_preflight_does_not_change_next_route():
    case = scenario()
    case["symptoms"] = ["config_invalid", "parallel_search", "model_onboarding"]
    result = route_scenario(case)
    assert result["next_action"] == "validate_configuration_before_benchmark"
    assert result["phases"]["preflight"] == [
        "onboard-model",
        "discover-training-system",
        "verify-training-semantics",
        "choose-parallel-layout",
    ]
    assert (
        "discover-training-system" in route_scenario(scenario())["phases"]["baseline"]
    )


@pytest.mark.parametrize(
    ("domain", "symptom", "excluded"),
    [
        ("kernel", "memory_bound", "manage-memory-lifetimes"),
        ("moe", "expert_imbalance", "profile-whole-update"),
        ("serving", "high_tpot", "optimize-speculative-decoding"),
        ("training", "oom", "recompute-policy"),
    ],
)
def test_symptom_alone_does_not_imply_specialization(domain, symptom, excluded):
    case = scenario(domain)
    case["symptoms"] = [symptom]
    phases = route_scenario(case)["phases"]
    assert all(excluded not in names for names in phases.values())


@pytest.mark.parametrize(
    ("domain", "symptoms", "expected"),
    [
        (
            "training",
            ["oom", "activation_peak"],
            ["manage-memory-lifetimes", "recompute-policy"],
        ),
        (
            "serving",
            ["high_tpot", "kv_pressure", "speculative_candidate"],
            ["optimize-kv-cache", "optimize-speculative-decoding"],
        ),
        ("kernel", ["memory_bound", "fusion_candidate"], ["optimize-kernel-fusion"]),
    ],
)
def test_evidence_selects_specialists(domain, symptoms, expected):
    case = scenario(domain)
    case["symptoms"] = symptoms
    assert route_scenario(case)["phases"]["specialists"] == expected


@pytest.mark.parametrize("has_baseline", [False, True])
def test_ascend_port_does_not_assume_verified_backend(has_baseline):
    case = scenario("kernel")
    case.update(symptoms=["ascend_port"], has_baseline=has_baseline)
    result = route_scenario(case)
    assert result["next_action"] == "verify_ascend_port_before_benchmark"
    assert result["phases"]["preflight"] == [
        "ascend-environment-check",
        "define-accelerator-reference",
        "port-kernel-to-ascend",
    ]
    assert "ascend-kernel-optimization" not in result["phases"]["specialists"]


def test_ascend_tuning_reuses_verified_port_only_when_requested():
    case = scenario("kernel")
    case.update(symptoms=["ascend_tuning"], has_baseline=True)
    result = route_scenario(case)
    assert "preflight" not in result["phases"]
    assert result["phases"]["specialists"] == ["ascend-kernel-optimization"]
    case["symptoms"].append("ascend_port")
    result = route_scenario(case)
    assert result["phases"]["preflight"][-1] == "port-kernel-to-ascend"
    assert result["phases"]["specialists"] == ["ascend-kernel-optimization"]
