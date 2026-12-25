"""Compare independent, equal-budget searches with a rule disabled and enabled."""

import argparse
from collections import Counter
from pathlib import Path

from autoresearch.common.json_io import json_fingerprint, print_json, read_json
from autoresearch.common.validation import exact_fields, required_text

from .benchmark_arms import EvidenceIndex
from .budget import CostLedger, serial_budget_limits, trial_usage
from .transfer_plan import REVISIONS, PlannedTask, check_receipt, validate_plan
from .transfer_results import pair_searches
from .trials import evaluate_trials


def _summarize_run(
    run: dict,
    task: PlannedTask,
    artifacts: EvidenceIndex,
    arm_costs: CostLedger,
    exclusions: list[str] | None,
) -> dict:
    budget, contract = task.budget, task.contract
    devices = contract["environment"]["device_count"]
    decisions, costs = evaluate_trials(
        run["trials"],
        devices,
        artifacts,
        contract,
        kernel_cases=task.kernel_cases,
    )
    ledger, usage = trial_usage(costs, decisions, devices)
    medians = {
        key: item["comparison"]["candidate"]["median"]
        for key, item in decisions.items()
        if item["decision"] == "accepted"
    }
    # A real search already consumed its budget. Truncating its log would hide costs.
    exceeded = serial_budget_limits(ledger.total.wall_seconds, devices, budget)
    if len(costs) > budget["max_experiments"]:
        exceeded.insert(0, "max_experiments")
    if exclusions is None:
        if exceeded:
            raise ValueError("Recorded search exceeded its planned budget")
        exclusions = []
    else:
        exclusions.extend(exceeded)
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
    if "evidence" in contract["measurement"]:
        result["window_reviews"] = {
            key: item["comparison"]["evidence"]
            for key, item in decisions.items()
            if "comparison" in item
        }
    baselines = [
        item["comparison"]["baseline"]["median"]
        for item in decisions.values()
        if "comparison" in item
    ]
    result["baseline_range"] = [min(baselines), max(baselines)] if baselines else None
    result["exclusions"] = exclusions
    if "run_id" in run:
        for field in ("run_id", "rule_observation", "termination"):
            result[field] = run[field]
    if task.kernel_cases is not None:
        result["kernel_reviews"] = {
            key: row["kernel"] for key, row in decisions.items() if "kernel" in row
        }
    return result


def _observations(plan, runs, tasks, arms, digest):
    if not isinstance(runs, list):
        raise ValueError("runs must be a list")
    artifacts = EvidenceIndex()
    observations = {}
    costs = {arm: CostLedger() for arm in arms}
    fields = REVISIONS | {"task_id", "repeat_id", "arm", "trials"}
    strict = plan.get("version") == 2
    if strict:
        fields.update({"plan_sha256", "run_id", "termination", "rule_observation"})
    for run in runs:
        exact_fields(run, fields, "search")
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
        try:
            exclusions = check_receipt(run, digest, artifacts.ids) if strict else None
            observations[key] = _summarize_run(
                run, tasks[task_id], artifacts, costs[arm], exclusions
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
    digest = json_fingerprint(plan)
    observations, costs = _observations(plan, runs, tasks, arms, digest)

    pairs, summaries = pair_searches(tasks, plan["repeat_ids"], arms, observations)
    totals = {}
    for arm in arms:
        recorded = [pair[arm] for pair in pairs if pair[arm] is not None]
        eligible = [row for row in recorded if not row["exclusions"]]
        successes = sum(row["best_id"] is not None for row in eligible)
        total = costs[arm].total.report()
        totals[arm] = {
            "planned": len(pairs),
            "not_recorded": len(pairs) - len(recorded),
            "excluded": len(recorded) - len(eligible),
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
        "plan_sha256": digest,
        "plan_version": plan.get("version", 1),
        "arms": totals,
        "pairs": pairs,
        "task_summaries": summaries,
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
                    "plan_sha256": json_fingerprint(plan),
                    "task_ids": list(tasks),
                    "plan_version": plan.get("version", 1),
                    "planned_pairs": len(tasks) * len(plan["repeat_ids"]),
                }
            )
        else:
            print_json(compare(plan, read_json(args.runs)))
    except (ValueError, OSError, OverflowError) as exc:
        parser.exit(1, f"Invalid transfer comparison: {exc}\n")


if __name__ == "__main__":
    main()
