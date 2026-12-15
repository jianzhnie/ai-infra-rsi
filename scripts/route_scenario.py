"""Route a structured performance scenario to existing Skills and evidence gates."""

import argparse
import json
from pathlib import Path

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
    "moe": ["profile-whole-update", "optimize-moe-load-balance"],
    "kernel": ["kernel-microbenchmark"],
}
DIAGNOSIS = {
    "training": ["diagnose-performance-bottleneck"],
    "serving": ["diagnose-serving-bottleneck"],
    "rl": ["validate-train-infer-consistency"],
    "moe": ["profile-collective-communication"],
    "kernel": ["optimize-kernel-end-to-end"],
}
SPECIALISTS = {
    "config_invalid": ["discover-training-system", "verify-training-semantics"],
    "low_mfu": ["choose-parallel-layout", "optimize-training-kernels"],
    "oom": ["manage-memory-lifetimes", "recompute-policy"],
    "pp_bubble": ["optimize-pipeline-schedule"],
    "long_context": ["optimize-context-parallel", "manage-memory-lifetimes"],
    "communication_exposed": [
        "profile-collective-communication",
        "optimize-communication-overlap",
    ],
    "host_bound": ["optimize-data-path", "optimize-graph-execution"],
    "kernel_bound": ["optimize-training-kernels", "kernel-microbenchmark"],
    "high_ttft": ["optimize-serving-scheduler"],
    "high_tpot": ["optimize-kv-cache", "optimize-speculative-decoding"],
    "p99": ["optimize-serving-scheduler"],
    "low_goodput": ["optimize-serving-scheduler", "plan-serving-capacity"],
    "kv_pressure": ["optimize-kv-cache"],
    "capacity_planning": ["plan-serving-capacity"],
    "speculative_candidate": ["optimize-speculative-decoding"],
    "slow_iteration": ["profile-rl-iteration"],
    "rollout_bound": ["optimize-rl-rollout", "benchmark-serving"],
    "actor_bound": ["optimize-training-throughput"],
    "weight_sync": ["profile-rl-iteration", "optimize-communication-overlap"],
    "policy_staleness": ["validate-train-infer-consistency", "optimize-rl-rollout"],
    "expert_imbalance": ["optimize-moe-load-balance"],
    "dispatch_bound": ["moe-ep-communication", "optimize-communication-overlap"],
    "expert_compute_bound": ["kernel-microbenchmark", "optimize-kernel-fusion"],
    "kernel_slow": ["kernel-microbenchmark"],
    "fusion_candidate": ["optimize-kernel-fusion"],
    "ascend_port": ["port-kernel-to-ascend", "ascend-kernel-optimization"],
    "memory_bound": ["manage-memory-lifetimes", "optimize-kernel-fusion"],
    "precision_candidate": ["optimize-precision-and-quantization"],
}
DOMAIN_SYMPTOMS = {
    "training": {
        "config_invalid",
        "low_mfu",
        "oom",
        "pp_bubble",
        "long_context",
        "communication_exposed",
        "host_bound",
        "kernel_bound",
        "precision_candidate",
    },
    "serving": {
        "high_ttft",
        "high_tpot",
        "p99",
        "low_goodput",
        "kv_pressure",
        "host_bound",
        "capacity_planning",
        "speculative_candidate",
        "precision_candidate",
    },
    "rl": {
        "slow_iteration",
        "rollout_bound",
        "actor_bound",
        "weight_sync",
        "policy_staleness",
        "communication_exposed",
    },
    "moe": {
        "expert_imbalance",
        "dispatch_bound",
        "expert_compute_bound",
        "communication_exposed",
        "precision_candidate",
    },
    "kernel": {
        "kernel_slow",
        "fusion_candidate",
        "ascend_port",
        "memory_bound",
        "precision_candidate",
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
    if not isinstance(scenario, dict) or set(scenario) != required:
        raise ValueError("Scenario has missing or unknown fields")
    for field in ("scenario_id", "objective", "hardware"):
        if not isinstance(scenario[field], str) or not scenario[field].strip():
            raise ValueError(f"{field} is required")
    domain = scenario["domain"]
    if domain not in WORKFLOWS:
        raise ValueError(f"Unsupported scenario domain: {domain!r}")
    if type(scenario["has_baseline"]) is not bool:
        raise ValueError("has_baseline must be boolean")
    symptoms = scenario["symptoms"]
    if not isinstance(symptoms, list) or not symptoms:
        raise ValueError("symptoms must be a nonempty list")
    if len(set(symptoms)) != len(symptoms) or any(
        symptom not in DOMAIN_SYMPTOMS[domain] for symptom in symptoms
    ):
        raise ValueError(f"Invalid or duplicate symptoms for {domain}")
    budget = scenario["budget"]
    if not isinstance(budget, dict) or set(budget) != {
        "max_experiments",
        "max_device_hours",
        "max_wall_seconds",
    }:
        raise ValueError("budget requires the three documented limits")
    if type(budget["max_experiments"]) is not int or budget["max_experiments"] < 1:
        raise ValueError("max_experiments must be positive")
    for field in ("max_device_hours", "max_wall_seconds"):
        if type(budget[field]) not in (int, float) or budget[field] <= 0:
            raise ValueError(f"{field} must be positive")
    specialists = []
    for symptom in symptoms:
        for skill in SPECIALISTS[symptom]:
            if skill not in specialists:
                specialists.append(skill)
    return {
        "scenario_id": scenario["scenario_id"],
        "primary_workflow": WORKFLOWS[domain],
        "phases": {
            "contract": ["define-performance-contract"],
            "baseline": BASELINES[domain],
            "diagnosis": DIAGNOSIS[domain],
            "specialists": specialists,
            "experiment": ["run-bounded-optimization-loop"],
            "decision": ["compare-performance-runs"],
        },
        "next_action": "collect_matched_baseline"
        if not scenario["has_baseline"]
        else "collect_diagnostic_evidence_then_select_one_hypothesis",
        "hardware_status": "unknown_requires_actual_capability_discovery",
        "selection_policy": "best_valid_candidate_within_contract_not_guaranteed_global_optimum",
        "budget": budget,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=Path)
    args = parser.parse_args()
    try:
        result = route_scenario(json.loads(args.scenario.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid scenario: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
