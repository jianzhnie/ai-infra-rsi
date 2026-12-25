"""Freeze held-out workloads and match independent search receipts to the plan."""

from dataclasses import dataclass

from autoresearch.common.json_io import json_fingerprint
from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    require_list_size,
    required_mapping,
    required_text,
)

from .benchmark import validate_settings, validate_workload
from .benchmark_arms import METRIC_REGISTRY, validate_environment
from .budget import validate_budget
from .kernel_cases import validate_cases
from .trials import claim_artifact, required_gates, trial_contract

REVISIONS = {"agent_revision", "evaluator_revision", "rule_revision"}


def _identifiers(values: list, label: str) -> set[str]:
    require_list_size(values, label, 1)
    ids = {required_text(item, label) for item in values}
    if any(item != item.strip() for item in ids):
        raise ValueError(f"Unexpected whitespace in {label}")
    if len(ids) != len(values):
        raise ValueError(f"Duplicate {label}")
    return ids


@dataclass(frozen=True)
class PlannedTask:
    contract: dict
    budget: dict
    kernel_cases: dict | None
    max_baseline_drift: float | None


def _task(task, *, strict):
    fields = {
        "task_id",
        "objective",
        "measurement",
        "workload",
        "baseline",
        "unit",
        "budget",
    }
    if strict:
        fields.add("max_baseline_drift")
    if isinstance(task, dict) and "kernel_cases" in task:
        fields.add("kernel_cases")
    exact_fields(task, fields, "holdout task")
    validate_budget(task["budget"], allow_zero=False)
    validate_settings(task)
    required_gates(task)
    objective = task["objective"]
    if set(objective) - {"metric", "direction", "constraints", "acceptance"}:
        raise ValueError("Unknown planned objective field")
    acceptance = objective.get("acceptance", {})
    if (
        "minimum_relative_improvement" not in acceptance
        or acceptance.get("max_relative_spread") is None
    ):
        raise ValueError("Plan requires explicit improvement and spread thresholds")
    if task["unit"] not in METRIC_REGISTRY[objective["metric"]][0]:
        raise ValueError("Invalid planned metric unit")
    baseline = exact_fields(
        task["baseline"], {"code_revision", "config_hash", "environment"}, "baseline"
    )
    validate_environment(baseline["environment"])
    contract = trial_contract(task, baseline, task["unit"])
    cases = None
    if "kernel_cases" in task:
        if objective["metric"] != "latency":
            raise ValueError("Kernel cases require caller latency")
        cases = validate_cases(task["kernel_cases"])
    elif strict and objective["metric"] == "latency":
        raise ValueError("Version 2 latency tasks require kernel_cases")
    drift = None
    if strict:
        drift = finite_number(
            task["max_baseline_drift"], "max_baseline_drift", allow_zero=True
        )
        if drift > 1:
            raise ValueError("max_baseline_drift exceeds one")
    return PlannedTask(contract, task["budget"], cases, drift)


def _workload_identity(workload):
    if any(value != value.strip() for value in workload.values()):
        raise ValueError("Unexpected whitespace in workload identity")
    return json_fingerprint(workload)


def validate_plan(plan: dict) -> dict[str, PlannedTask]:
    """An unversioned plan can check source IDs only. V2 checks workload content too."""
    required_mapping(plan, "plan")
    version = plan.get("version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Unsupported transfer plan version")
    fields = REVISIONS | {"tasks", "repeat_ids", "include_sweep"}
    if "version" in plan:
        fields.add("version")
    fields.add("source_workloads" if version == 2 else "source_task_ids")
    exact_fields(plan, fields, "plan")
    for key in sorted(REVISIONS):
        required_text(plan[key], key)
    if type(plan["include_sweep"]) is not bool:
        raise ValueError("include_sweep must be boolean")
    _identifiers(plan["repeat_ids"], "repeat_ids")
    development = set()
    if version == 2:
        sources = required_mapping(plan["source_workloads"], "source_workloads")
        _identifiers(list(sources), "source_workloads")
        for workload in sources.values():
            validate_workload(workload)
            development.add(_workload_identity(workload))
    else:
        sources = _identifiers(plan["source_task_ids"], "source_task_ids")
    require_list_size(plan["tasks"], "holdout tasks", 1)
    tasks = {}
    seen = set()
    for row in plan["tasks"]:
        task = _task(row, strict=version == 2)
        key = row["task_id"]
        if key != key.strip():
            raise ValueError("Unexpected whitespace in task_id")
        if key in tasks:
            raise ValueError("Duplicate task_id")
        if key in sources or (
            version == 2 and _workload_identity(row["workload"]) in development
        ):
            raise ValueError(f"Holdout workload {key} was used to develop the rule")
        if version == 2:
            # Changing just the label, budget or threshold does not create a new task.
            identity = json_fingerprint(
                {
                    "workload": row["workload"],
                    "environment": task.contract["environment"],
                    "metric": row["objective"]["metric"],
                    "boundary": row["measurement"]["boundary"],
                }
            )
            if identity in seen:
                raise ValueError(
                    "Duplicate holdout workload; use repeat_ids for repeated searches"
                )
            seen.add(identity)
        tasks[key] = task
    return tasks


def check_receipt(run, digest, artifacts):
    if run["plan_sha256"] != digest:
        raise ValueError("Search plan_sha256 differs from frozen plan")
    claim_artifact(artifacts, run["run_id"], "run_id")
    if run["termination"] not in ("completed", "interrupted"):
        raise ValueError("Unknown search termination")
    if run["rule_observation"] not in ("absent", "applied", "unknown"):
        raise ValueError("Unknown rule_observation")
    expected = "applied" if run["arm"] == "treatment" else "absent"
    reasons = []
    if run["termination"] == "interrupted":
        reasons.append("interrupted")
    if run["rule_observation"] != expected:
        reasons.append("rule_observation")
    return reasons
