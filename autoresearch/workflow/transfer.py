"""Compare independent, equal-budget searches with a rule disabled and enabled."""

import argparse
from collections import Counter
from pathlib import Path

from autoresearch.common.json_io import print_json, read_json
from autoresearch.common.stats import ratio
from autoresearch.common.validation import (
    exact_fields,
    require_list_size,
    required_text,
)

from .benchmark import validate_settings
from .benchmark_arms import METRIC_REGISTRY, validate_environment
from .budget import CostLedger, serial_budget_limit, trial_usage, validate_budget
from .kernel_cases import validate_cases
from .trials import evaluate_trials, required_gates, trial_contract

REVISIONS = {"agent_revision", "evaluator_revision", "rule_revision"}


def _identifiers(values: list, label: str) -> set[str]:
    require_list_size(values, label, 1)
    ids = {required_text(item, label) for item in values}
    if any(item != item.strip() for item in ids):
        raise ValueError(f"Unexpected whitespace in {label}")
    if len(ids) != len(values):
        raise ValueError(f"Duplicate {label}")
    return ids


def validate_plan(plan: dict) -> dict:
    """Freeze the denominator and the full measurement contract without using outcomes."""
    exact_fields(
        plan,
        REVISIONS | {"tasks", "source_task_ids", "repeat_ids", "include_sweep"},
        "plan",
    )
    for key in sorted(REVISIONS):
        required_text(plan[key], key)
    if type(plan["include_sweep"]) is not bool:
        raise ValueError("include_sweep must be boolean")
    sources = _identifiers(plan["source_task_ids"], "source_task_ids")
    _identifiers(plan["repeat_ids"], "repeat_ids")
    fields = {
        "task_id",
        "objective",
        "measurement",
        "workload",
        "baseline",
        "unit",
        "budget",
    }
    tasks = {}
    require_list_size(plan["tasks"], "holdout tasks", 1)
    for task in plan["tasks"]:
        has_cases = isinstance(task, dict) and "kernel_cases" in task
        exact_fields(
            task, fields | {"kernel_cases"} if has_cases else fields, "holdout task"
        )
        key = required_text(task["task_id"], "task_id")
        if key in tasks:
            raise ValueError("Duplicate task_id")
        if key != key.strip():
            raise ValueError("Unexpected whitespace in task_id")
        if key in sources:
            raise ValueError(f"Holdout task {key} was used to develop the rule")
        validate_budget(task["budget"], allow_zero=False)
        validate_settings(task)
        required_gates(task)
        objective = task["objective"]
        if has_cases and objective["metric"] != "latency":
            raise ValueError("Kernel cases require caller latency")
        cases = validate_cases(task["kernel_cases"]) if has_cases else None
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
            task["baseline"],
            {"code_revision", "config_hash", "environment"},
            "baseline",
        )
        validate_environment(baseline["environment"])
        tasks[key] = (
            trial_contract(task, baseline, task["unit"]),
            task["budget"],
            cases,
        )
    return tasks


def _summarize_run(
    trials: list,
    contract: dict,
    budget: dict,
    artifacts: set[str],
    arm_costs: CostLedger,
    kernel_cases: dict | None,
) -> dict:
    devices = contract["environment"]["device_count"]
    decisions, costs = evaluate_trials(
        trials, devices, artifacts, contract, kernel_cases=kernel_cases
    )
    ledger, usage = trial_usage(costs, decisions, devices)
    medians = {
        key: item["comparison"]["candidate"]["median"]
        for key, item in decisions.items()
        if item["decision"] == "accepted"
    }
    # A real search already consumed its budget. Truncating its log would hide costs.
    if len(costs) > budget["max_experiments"] or serial_budget_limit(
        ledger.total.wall_seconds, devices, budget
    ):
        raise ValueError("Recorded search exceeded its planned budget")
    for outcome, cost in ledger.groups.items():
        arm_costs.add(outcome, cost)
    select = max if contract["objective"]["direction"] == "maximize" else min
    best = select(medians, key=medians.__getitem__, default=None)
    result = {
        "outcomes": {key: item["decision"] for key, item in decisions.items()},
        **usage,
        "best_id": best,
        "best_median": medians.get(best),
    }
    if kernel_cases is not None:
        result["kernel_reviews"] = {
            key: row["kernel"] for key, row in decisions.items() if "kernel" in row
        }
    return result


def _pair_outcome(control, treatment, direction):
    if control is None or treatment is None:
        return "unpaired", None
    a, b = control["best_median"], treatment["best_median"]
    if a is None or b is None:
        if a is None and b is None:
            return "neither_confirmed", None
        return ("control_only" if b is None else "treatment_only"), None
    return "both_confirmed", ratio(b - a if direction == "maximize" else a - b, a)


def _observations(plan, runs, tasks, arms):
    if not isinstance(runs, list):
        raise ValueError("runs must be a list")
    artifacts = set()
    observations = {}
    costs = {arm: CostLedger() for arm in arms}
    for run in runs:
        exact_fields(
            run, REVISIONS | {"task_id", "repeat_id", "arm", "trials"}, "search"
        )
        task_id = required_text(run["task_id"], "task_id")
        arm, repeat = run["arm"], run["repeat_id"]
        if task_id not in tasks or arm not in arms or repeat not in plan["repeat_ids"]:
            raise ValueError("Search outside the planned tasks, arms or repeats")
        key = (task_id, repeat, arm)
        if key in observations:
            raise ValueError(f"Duplicate search {key}")
        expected = {
            "agent_revision": None if arm == "sweep" else plan["agent_revision"],
            "evaluator_revision": plan["evaluator_revision"],
            "rule_revision": plan["rule_revision"] if arm == "treatment" else None,
        }
        for field, revision in expected.items():
            if run[field] != revision:
                raise ValueError(f"Unexpected {field} in search {key}")
        contract, budget, cases = tasks[task_id]
        try:
            observations[key] = _summarize_run(
                run["trials"], contract, budget, artifacts, costs[arm], cases
            )
        except ValueError as exc:
            raise ValueError(f"Search {key}: {exc}") from exc
    return observations, costs


def compare(plan: dict, runs: list) -> dict:
    """Keep every planned task and repeat, including those with no recorded searches."""
    tasks = validate_plan(plan)
    arms = ["control", "treatment"]
    if plan["include_sweep"]:
        arms.append("sweep")
    observations, costs = _observations(plan, runs, tasks, arms)

    pairs = []
    for task_id, (contract, _, _) in tasks.items():
        objective = contract["objective"]
        for repeat in plan["repeat_ids"]:
            rows = {arm: observations.get((task_id, repeat, arm)) for arm in arms}
            outcome, improvement = _pair_outcome(
                rows["control"], rows["treatment"], objective["direction"]
            )
            pairs.append(
                {
                    "task_id": task_id,
                    "repeat_id": repeat,
                    "metric": objective["metric"],
                    "unit": contract["unit"],
                    "direction": objective["direction"],
                    **rows,
                    "outcome": outcome,
                    "relative_improvement": improvement,
                }
            )

    totals = {}
    for arm in arms:
        recorded = [pair[arm] for pair in pairs if pair[arm] is not None]
        successes = sum(row["best_id"] is not None for row in recorded)
        total = costs[arm].total.report()
        totals[arm] = {
            "planned": len(pairs),
            "not_recorded": len(pairs) - len(recorded),
            "confirmed": successes,
            "success_rate": successes / len(pairs),
            "trial_counts": {
                label: cost.count for label, cost in costs[arm].groups.items()
            },
            "cost_by_outcome": costs[arm].breakdown(),
            "device_hours": total["device_hours"],
            "wall_seconds": total["wall_seconds"],
        }
    return {
        **{key: plan[key] for key in sorted(REVISIONS)},
        "arms": totals,
        "pairs": pairs,
        "pair_counts": dict(Counter(item["outcome"] for item in pairs)),
        "decision": "human_review_required",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument(
        "runs",
        type=Path,
        nargs="?",
        help="Omit to validate the plan before collecting results",
    )
    args = parser.parse_args()
    try:
        plan = read_json(args.plan)
        if args.runs is None:
            tasks = validate_plan(plan)
            print_json(
                {
                    "task_ids": list(tasks),
                    "planned_pairs": len(tasks) * len(plan["repeat_ids"]),
                }
            )
        else:
            print_json(compare(plan, read_json(args.runs)))
    except (ValueError, OSError, OverflowError) as exc:
        parser.exit(1, f"Invalid transfer comparison: {exc}\n")


if __name__ == "__main__":
    main()
