"""Validate and compare contract-matched task evidence without executing it."""

import argparse
import json
from pathlib import Path
from typing import Literal, TypedDict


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


def validate(report: TaskReport) -> TaskReport:
    if (
        not isinstance(report, dict)
        or type(report.get("version")) is not int
        or report["version"] != 1
    ):
        raise ValueError("Expected an object with version 1")
    for field in ("task_id", "objective", "revision"):
        if not isinstance(report.get(field), str) or not report[field].strip():
            raise ValueError(f"Missing {field}")
    criteria = report.get("criteria")
    if not isinstance(criteria, list) or not criteria:
        raise ValueError("criteria must be a nonempty list")
    ids = set()
    for item in criteria:
        if not isinstance(item, dict):
            raise ValueError("Each criterion must be an object")
        for field in ("id", "expected"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"Missing criterion {field}")
        if item["id"] in ids:
            raise ValueError("Duplicate criterion id")
        ids.add(item["id"])
        status = item.get("status")
        if status not in ("passed", "failed", "not_run", "not_applicable"):
            raise ValueError("Invalid criterion status")
        if status in ("passed", "failed"):
            evidence = item.get("evidence")
            if not isinstance(evidence, dict):
                raise ValueError("Executed criteria require evidence")
            for field in ("command", "result", "artifact"):
                if (
                    not isinstance(evidence.get(field), str)
                    or not evidence[field].strip()
                ):
                    raise ValueError(f"Missing evidence {field}")
        elif not isinstance(item.get("reason"), str) or not item["reason"].strip():
            raise ValueError("Unexecuted criteria require a reason")
    return report


def validate_contract(report: TaskReport, contract: TaskContract) -> TaskReport:
    """Match a result to independently recorded acceptance criteria."""
    validate(report)
    if not isinstance(contract, dict) or contract.get("task_id") != report["task_id"]:
        raise ValueError("Task identity does not match contract")
    if contract.get("objective") != report["objective"]:
        raise ValueError("Task objective does not match contract")
    expected = contract.get("criteria")
    if not isinstance(expected, list) or not expected:
        raise ValueError("Contract requires acceptance criteria")
    mapping = {}
    for item in expected:
        if not isinstance(item, dict):
            raise ValueError("Invalid contract criterion")
        for field in ("id", "expected"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"Missing contract {field}")
        if item["id"] in mapping:
            raise ValueError("Duplicate contract criterion")
        mapping[item["id"]] = item["expected"]
    actual = {item["id"]: item["expected"] for item in report["criteria"]}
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
    parser = argparse.ArgumentParser(description=__doc__)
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
            report = validate(_read_json(args.report))
            if args.contract:
                validate_contract(report, _read_json(args.contract))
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
