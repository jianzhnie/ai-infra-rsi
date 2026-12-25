"""Shared validation for recorded screening and independent confirmation trials."""

from decimal import Decimal

from autoresearch.common.decisions import comparison_decision
from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    required_text,
    unique_records,
)

from .benchmark import validate
from .benchmark_arms import arm_identity

TRAINING = {"loss", "grad", "recovery"}
SERVING = {"quality", "tail_latency", "failure_rate"}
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
    else:
        raise ValueError(
            "Expected throughput or goodput maximization, or caller latency minimization"
        )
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


def _confirmation(evidence, devices, artifacts):
    exact_fields(
        evidence, {"screen_id", "confirmation_id", "checks", "benchmark"}, "evidence"
    )
    for field in ("screen_id", "confirmation_id"):
        artifact = required_text(evidence[field], field)
        if artifact != artifact.strip():
            raise ValueError(f"Unexpected whitespace in {field}")
        if artifact in artifacts:
            raise ValueError("Duplicate screen or confirmation evidence")
        artifacts.add(artifact)
    record = evidence["benchmark"]
    if not isinstance(record, dict) or record.get("version") != 2:
        raise ValueError("Confirmation requires Benchmark v2")
    summary = validate(record)
    checks = exact_fields(evidence["checks"], required_gates(record), "gates")
    if any(value not in ("passed", "failed", "unknown") for value in checks.values()):
        raise ValueError("Invalid gate status")
    baseline, candidate = record["arms"]
    if baseline["environment"]["device_count"] != devices:
        raise ValueError("Device count differs from replay")
    decision = comparison_decision(
        rejected=summary["decision"] == "rejected" or "failed" in checks.values(),
        uncertain=summary["decision"] == "inconclusive" or "unknown" in checks.values(),
    )
    return (
        trial_contract(record, baseline, baseline["raw_metrics"]["unit"]),
        arm_identity(candidate),
        {"decision": decision, "checks": checks, "comparison": summary},
    )


def evaluate_trials(
    trials: list, devices: int, artifacts: set[str], contract: dict | None = None
):
    """Share evidence IDs across independent runs, but deduplicate candidates per run."""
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
            trial["evidence"], devices, artifacts
        )
        if contract is not None and contract != current:
            raise ValueError("Incompatible benchmark contracts or baselines")
        contract = current
        if identity in identities:
            raise ValueError("Duplicate candidate")
        identities.add(identity)
        decisions[key] = decision
    return decisions, cost
