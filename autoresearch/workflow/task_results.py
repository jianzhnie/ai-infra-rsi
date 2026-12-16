"""Validate and compare contract-matched task evidence without executing it."""

import argparse
import json
from pathlib import Path
from typing import Literal, TypedDict

from autoresearch.validation import required_text


class TaskEvidence(TypedDict):
    command: str
    result: str
    artifact: str


class AcceptanceCriterion(TypedDict):
    id: str
    expected: str


class CriterionStatus(AcceptanceCriterion):
    status: Literal["passed", "failed", "not_run", "not_applicable"]


class CriterionResult(CriterionStatus, total=False):
    evidence: TaskEvidence
    reason: str


class TaskContract(TypedDict):
    task_id: str
    objective: str
    criteria: list[AcceptanceCriterion]


class TaskReport(TypedDict):
    version: Literal[1]
    task_id: str
    objective: str
    revision: str
    criteria: list[CriterionResult]


class CriterionComparison(TypedDict):
    id: str
    baseline: Literal["passed", "failed", "not_run", "not_applicable"]
    candidate: Literal["passed", "failed", "not_run", "not_applicable"]


class TaskComparison(TypedDict):
    task_id: str
    baseline_revision: str
    candidate_revision: str
    criteria: list[CriterionComparison]
    regressions: list[str]
    unverified: list[str]
    failures: list[str]
    decision: Literal["human_review_required"]


def _criteria_by_id(criteria: object, label: str) -> dict[str, str]:
    if not isinstance(criteria, list) or not criteria:
        raise ValueError(f"{label} criteria must be a nonempty list")
    mapping = {}
    for item in criteria:
        if not isinstance(item, dict):
            raise ValueError(f"Each {label} criterion must be an object")
        identifier = required_text(item.get("id"), f"{label} criterion id")
        if identifier in mapping:
            raise ValueError(f"Duplicate {label} criterion id")
        mapping[identifier] = required_text(
            item.get("expected"), f"{label} criterion expected"
        )
    return mapping


def _validate_report(report: TaskReport) -> dict[str, str]:
    if (
        not isinstance(report, dict)
        or type(report.get("version")) is not int
        or report["version"] != 1
    ):
        raise ValueError("Expected an object with version 1")
    for field in ("task_id", "objective", "revision"):
        required_text(report.get(field), field)
    actual = _criteria_by_id(report.get("criteria"), "report")
    for item in report["criteria"]:
        status = item.get("status")
        if status not in ("passed", "failed", "not_run", "not_applicable"):
            raise ValueError("Invalid criterion status")
        if status in ("passed", "failed"):
            evidence = item.get("evidence")
            if not isinstance(evidence, dict):
                raise ValueError("Executed criteria require evidence")
            for field in ("command", "result", "artifact"):
                required_text(evidence.get(field), f"evidence {field}")
        else:
            required_text(item.get("reason"), "reason")
    return actual


def validate(report: TaskReport) -> TaskReport:
    _validate_report(report)
    return report


def validate_contract(report: TaskReport, contract: TaskContract) -> TaskReport:
    """Match a result to independently recorded acceptance criteria."""
    actual = _validate_report(report)
    if not isinstance(contract, dict) or contract.get("task_id") != report["task_id"]:
        raise ValueError("Task identity does not match contract")
    if contract.get("objective") != report["objective"]:
        raise ValueError("Task objective does not match contract")
    mapping = _criteria_by_id(contract.get("criteria"), "contract")
    if actual != mapping:
        raise ValueError("Report criteria differ from contract")
    return report


def compare(
    contract: TaskContract, baseline: TaskReport, candidate: TaskReport
) -> TaskComparison:
    """Expose status changes for human review; never promote changes."""
    validate_contract(baseline, contract)
    validate_contract(candidate, contract)
    if baseline["revision"] == candidate["revision"]:
        raise ValueError("Baseline and candidate revisions must differ")
    old = {item["id"]: item["status"] for item in baseline["criteria"]}
    changes: list[CriterionComparison] = []
    for item in candidate["criteria"]:
        before, after = old[item["id"]], item["status"]
        changes.append({"id": item["id"], "baseline": before, "candidate": after})
    return {
        "task_id": candidate["task_id"],
        "baseline_revision": baseline["revision"],
        "candidate_revision": candidate["revision"],
        "criteria": changes,
        "regressions": [
            item["id"]
            for item in changes
            if item["baseline"] == "passed" and item["candidate"] != "passed"
        ],
        "unverified": [
            item["id"]
            for item in changes
            if item["candidate"] in ("not_run", "not_applicable")
        ],
        "failures": [item["id"] for item in changes if item["candidate"] == "failed"],
        "decision": "human_review_required",
    }


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python3 -m autoresearch.workflow.task_results", description=__doc__
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate", help="Validate a task report")
    validate_parser.add_argument("report", type=Path)
    validate_parser.add_argument(
        "--contract", type=Path, help="Compare with fixed task criteria"
    )
    compare_parser = subparsers.add_parser("compare", help="Compare two task reports")
    for name in ("contract", "baseline", "candidate"):
        compare_parser.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            report = _read_json(args.report)
            if args.contract:
                validate_contract(report, _read_json(args.contract))
            else:
                validate(report)
        else:
            result = compare(
                *(
                    _read_json(path)
                    for path in (args.contract, args.baseline, args.candidate)
                )
            )
    except (OSError, ValueError) as error:
        label = "report" if args.command == "validate" else "comparison"
        parser.exit(1, f"Invalid {label}: {error}\n")
    if args.command == "validate":
        print("Report structure valid; evidence authenticity was not verified.")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
