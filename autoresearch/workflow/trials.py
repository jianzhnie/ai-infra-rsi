"""Shared validation for recorded screening and independent confirmation trials."""

import math
from decimal import Decimal

from autoresearch.common.decisions import comparison_decision
from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    unique_records,
)

from .benchmark import validate
from .benchmark_arms import EvidenceIndex, arm_identity, claim_artifact
from .kernel_cases import review_kernel

TRAINING = {"loss", "grad", "recovery"}
SERVING = {"quality", "tail_latency", "failure_rate"}
RL = {
    "reward_quality",
    "policy_freshness",
    "train_infer_consistency",
    "training_semantics",
    "recovery",
}
KERNEL = {"numerics", "dispatch", "representative_shapes"}


def required_gates(record: dict) -> set[str]:
    """A faster isolated kernel cannot confirm an improvement for its caller."""
    objective = record["objective"]
    metric = objective["metric"]
    direction = objective["direction"]
    if metric == "latency" and direction == "minimize":
        boundary = record["measurement"]["boundary"]
        if boundary == "complete_optimizer_update":
            gates = TRAINING | KERNEL
        elif boundary == "end_to_end_request":
            gates = SERVING | KERNEL
        else:
            raise ValueError(
                "Kernel latency requires a full training or serving caller"
            )
    elif metric == "effective_tokens_per_second" and direction == "maximize":
        gates = TRAINING
    elif metric == "goodput" and direction == "maximize":
        gates = SERVING
    elif metric == "accepted_samples_per_second" and direction == "maximize":
        gates = RL
    else:
        raise ValueError(
            "Expected throughput, goodput or accepted sample maximization, or caller latency minimization"
        )
    expected = {
        "effective_tokens_per_second": "complete_optimizer_update",
        "goodput": "request_window",
        "accepted_samples_per_second": "complete_rl_iteration",
    }.get(metric)
    if expected and record["measurement"]["boundary"] != expected:
        raise ValueError(f"Expected measurement boundary {expected}")
    if gates >= TRAINING and not any(
        item["metric"] == "peak_memory_bytes" and item["op"] == "<="
        for item in objective.get("constraints", [])
    ):
        raise ValueError("Training requires a peak memory limit")
    return gates


def trial_contract(record: dict, baseline: dict, unit: str) -> dict:
    """Independent baseline samples can vary, but their identity and units cannot."""
    return {
        **{
            key: record[key]
            for key in ("task_id", "workload", "measurement", "objective")
        },
        "baseline": arm_identity(baseline),
        "environment": baseline["environment"],
        "unit": unit,
    }


def _confirmation(evidence, devices, index: EvidenceIndex, kernel_cases):
    fields = {"screen_id", "confirmation_id", "checks", "benchmark"}
    if kernel_cases is not None:
        fields.add("kernel")
    exact_fields(evidence, fields, "evidence")
    for field in ("screen_id", "confirmation_id"):
        claim_artifact(index.ids, evidence[field], field)
    record = evidence["benchmark"]
    if not isinstance(record, dict) or record.get("version") != 2:
        raise ValueError("Confirmation requires Benchmark v2")
    summary = validate(record, evidence_index=index)
    if (
        "evidence" in summary
        and summary["metric"] == "latency"
        and kernel_cases is None
    ):
        raise ValueError("Raw caller latency requires planned kernel_cases")
    checks = exact_fields(evidence["checks"], required_gates(record), "gates")
    if any(value not in ("passed", "failed", "unknown") for value in checks.values()):
        raise ValueError("Invalid gate status")
    baseline, candidate = record["arms"]
    if baseline["environment"]["device_count"] != devices:
        raise ValueError("Device count differs from replay")
    result = {"checks": checks, "comparison": summary}
    verdicts = [summary["decision"]]
    if kernel_cases is not None:
        review = review_kernel(evidence["kernel"], kernel_cases, record)
        for case in review["cases"].values():
            claim_artifact(index.ids, case["artifact_id"], "artifact_id")
        result["kernel"] = review
        verdicts.append(review["decision"])
    result["decision"] = comparison_decision(
        rejected="rejected" in verdicts or "failed" in checks.values(),
        uncertain="inconclusive" in verdicts or "unknown" in checks.values(),
    )
    return (
        trial_contract(record, baseline, baseline["raw_metrics"]["unit"]),
        arm_identity(candidate),
        result,
    )


def evaluate_trials(
    trials: list,
    devices: int,
    artifacts: set[str] | EvidenceIndex,
    contract: dict | None = None,
    *,
    kernel_cases: dict | None = None,
):
    """Share evidence IDs across independent runs, but deduplicate candidates per run."""
    index = EvidenceIndex(artifacts) if isinstance(artifacts, set) else artifacts
    decisions = {}
    cost = {}
    identities = set()
    for trial in unique_records(
        trials, {"id", "status", "seconds", "evidence"}, "trial", "id"
    ):
        key = trial["id"]
        finite_number(trial["seconds"], "seconds")
        cost[key] = Decimal(str(trial["seconds"]))
        if trial["status"] in ("oom", "timeout", "failed"):
            if trial["evidence"] is not None:
                raise ValueError("Failed trial cannot carry confirmation")
            decisions[key] = {"decision": trial["status"]}
            continue
        if trial["status"] != "completed":
            raise ValueError("Unknown trial status")
        current, identity, decision = _confirmation(
            trial["evidence"], devices, index, kernel_cases
        )
        # Both arms run serially. Even before warmup and screening, their
        # declared windows are a lower bound on the all-in trial duration.
        measured = math.fsum(
            row["wall_seconds"]
            for windows in decision["comparison"].get("evidence", {}).values()
            for row in windows
        )
        if measured > trial["seconds"] and not math.isclose(
            measured, trial["seconds"], rel_tol=1e-15
        ):
            raise ValueError("Trial cost is shorter than its serial windows")
        if contract is not None and contract != current:
            raise ValueError("Incompatible benchmark contracts or baselines")
        contract = current
        if identity in identities:
            raise ValueError("Duplicate candidate")
        identities.add(identity)
        decisions[key] = decision
    return decisions, cost
