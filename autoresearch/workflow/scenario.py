"""Route a structured performance scenario to existing Skills and evidence gates."""

import argparse
from pathlib import Path

from autoresearch.common.json_io import print_json, read_json
from autoresearch.common.validation import exact_fields, required_text

from .budget import validate_budget

WORKFLOWS = {
    "training": "optimize-training-throughput",
    "serving": "optimize-inference-serving",
    "rl": "optimize-rl-throughput",
    "moe": "optimize-moe-system",
    "kernel": "optimize-kernel-end-to-end",
}
BASELINES = {
    "training": [
        "discover-training-system",
        "compute-model-mfu",
        "profile-whole-update",
    ],
    "serving": ["benchmark-serving"],
    "rl": ["profile-rl-iteration"],
    "moe": ["optimize-moe-load-balance"],
    "kernel": ["kernel-microbenchmark"],
}
DIAGNOSIS = {
    "training": ["diagnose-performance-bottleneck"],
    "serving": ["diagnose-serving-bottleneck"],
    "rl": ["validate-train-infer-consistency"],
    "moe": ["profile-collective-communication"],
    "kernel": ["diagnose-performance-bottleneck"],
}
# Empty lists indicate coverage by the workflow or another phase.
DOMAIN_SYMPTOMS = {
    "training": {
        "model_onboarding": [],
        "parallel_search": ["verify-training-semantics"],
        "config_invalid": [],
        "low_mfu": ["choose-parallel-layout", "optimize-training-kernels"],
        "oom": ["manage-memory-lifetimes"],
        "activation_peak": ["manage-memory-lifetimes", "recompute-policy"],
        "pp_bubble": ["optimize-pipeline-schedule"],
        "long_context": ["optimize-context-parallel", "manage-memory-lifetimes"],
        "communication_exposed": [
            "profile-collective-communication",
            "optimize-communication-overlap",
        ],
        "host_bound": ["optimize-data-path", "optimize-graph-execution"],
        "kernel_bound": ["optimize-training-kernels", "kernel-microbenchmark"],
        "precision_candidate": ["optimize-precision-and-quantization"],
    },
    "serving": {
        "model_onboarding": [],
        "serving_sweep": ["optimize-serving-scheduler", "plan-serving-capacity"],
        "host_bound": ["optimize-serving-scheduler", "optimize-graph-execution"],
        "high_ttft": ["optimize-serving-scheduler"],
        "high_tpot": [],
        "p99": ["optimize-serving-scheduler"],
        "low_goodput": ["optimize-serving-scheduler", "plan-serving-capacity"],
        "kv_pressure": ["optimize-kv-cache"],
        "capacity_planning": ["plan-serving-capacity"],
        "speculative_candidate": ["optimize-speculative-decoding"],
        "precision_candidate": ["optimize-precision-and-quantization"],
    },
    "rl": {
        "communication_exposed": [
            "profile-collective-communication",
            "optimize-communication-overlap",
        ],
        "slow_iteration": [],
        "rollout_bound": ["benchmark-serving"],
        "actor_bound": ["optimize-training-throughput"],
        "weight_sync": ["optimize-communication-overlap"],
        "policy_staleness": [],
    },
    "moe": {
        "communication_exposed": ["optimize-communication-overlap"],
        "expert_imbalance": [],
        "dispatch_bound": ["moe-ep-communication", "optimize-communication-overlap"],
        "expert_compute_bound": ["kernel-microbenchmark", "optimize-kernel-fusion"],
        "precision_candidate": ["optimize-precision-and-quantization"],
    },
    "kernel": {
        "kernel_slow": [],
        "fusion_candidate": ["optimize-kernel-fusion"],
        "ascend_port": [],
        "ascend_tuning": ["ascend-kernel-optimization"],
        "memory_bound": [],
        "precision_candidate": ["optimize-precision-and-quantization"],
    },
}


def route_scenario(scenario: dict) -> dict:
    required = {
        "scenario_id",
        "domain",
        "objective",
        "hardware",
        "has_baseline",
        "symptoms",
        "budget",
    }
    exact_fields(scenario, required, "Scenario")
    for field in ("scenario_id", "objective", "hardware"):
        required_text(scenario[field], field)
    domain = required_text(scenario["domain"], "domain")
    if domain not in WORKFLOWS:
        raise ValueError(f"Unsupported scenario domain: {domain!r}")
    if type(scenario["has_baseline"]) is not bool:
        raise ValueError("has_baseline must be boolean")
    symptoms = scenario["symptoms"]
    if not isinstance(symptoms, list) or not symptoms:
        raise ValueError("symptoms must be a nonempty list")
    for symptom in symptoms:
        required_text(symptom, "symptoms")
        if symptom not in DOMAIN_SYMPTOMS[domain]:
            raise ValueError(f"Invalid symptoms for {domain}")
    if len(set(symptoms)) != len(symptoms):
        raise ValueError(f"Duplicate symptoms for {domain}")
    budget = scenario["budget"]
    validate_budget(budget, allow_zero=False)
    action = (
        "collect_diagnostic_evidence_then_select_one_hypothesis"
        if scenario["has_baseline"]
        else "collect_matched_baseline"
    )
    preflight = []
    if "ascend_port" in symptoms:
        preflight.extend(
            [
                "ascend-environment-check",
                "define-accelerator-reference",
                "port-kernel-to-ascend",
            ]
        )
        action = "verify_ascend_port_before_benchmark"
    if "model_onboarding" in symptoms:
        preflight.append("onboard-model")
        action = "check_model_mapping_then_verify_runtime"
    if "config_invalid" in symptoms:
        preflight.extend(["discover-training-system", "verify-training-semantics"])
        action = "validate_configuration_before_benchmark"
    if "parallel_search" in symptoms:
        # An existing baseline cannot attest to a new layout. Preserve any
        # earlier preflight action (model mapping or configuration repair).
        if not preflight:
            action = "screen_parallel_layouts_then_validate_baseline"
        preflight.append("choose-parallel-layout")
    # A skill is loaded at its earliest phase. Never modify shared route lists.
    phases = {
        "contract": ["define-performance-contract"],
        **({"preflight": preflight} if preflight else {}),
        "baseline": BASELINES[domain],
        "diagnosis": DIAGNOSIS[domain],
        "specialists": [
            skill for symptom in symptoms for skill in DOMAIN_SYMPTOMS[domain][symptom]
        ],
        "experiment": ["run-bounded-optimization-loop"],
        "decision": ["compare-performance-runs"],
    }
    seen = {WORKFLOWS[domain]}
    for phase, names in phases.items():
        phases[phase] = [name for name in dict.fromkeys(names) if name not in seen]
        seen.update(names)
    return {
        "scenario_id": scenario["scenario_id"],
        "primary_workflow": WORKFLOWS[domain],
        "phases": phases,
        "next_action": action,
        "hardware_status": "unknown_requires_actual_capability_discovery",
        "selection_policy": "best_valid_candidate_within_contract_not_guaranteed_global_optimum",
        "budget": budget,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python3 -m autoresearch.workflow.scenario", description=__doc__
    )
    parser.add_argument("scenario", type=Path)
    args = parser.parse_args()
    try:
        result = route_scenario(read_json(args.scenario))
        print_json(result)
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(1, f"Invalid scenario: {error}\n")


if __name__ == "__main__":
    main()
