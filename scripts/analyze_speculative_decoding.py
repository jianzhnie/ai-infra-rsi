"""Summarize speculative decoding acceptance, full cost, and output evidence."""

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from autoresearch.performance.numbers import finite_number
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autoresearch.performance.numbers import finite_number

RECORD_FIELDS = {
    "workload_key",
    "baseline_ms",
    "speculative_ms",
    "drafted_tokens",
    "accepted_draft_tokens",
    "target_forward_calls",
    "outputs_match",
}


def summarize_speculative(records: list[dict]) -> dict:
    if not isinstance(records, list) or not records:
        raise ValueError("Speculative analysis requires a nonempty record list")
    workloads = set()
    results = []
    for record in records:
        if not isinstance(record, dict) or set(record) != RECORD_FIELDS:
            raise ValueError("Speculative record has missing or unknown fields")
        if (
            not isinstance(record["workload_key"], str)
            or not record["workload_key"].strip()
        ):
            raise ValueError("workload_key is required")
        if record["workload_key"] in workloads:
            raise ValueError("Duplicate workload_key")
        workloads.add(record["workload_key"])
        baseline = finite_number(record["baseline_ms"], "baseline_ms")
        speculative = finite_number(record["speculative_ms"], "speculative_ms")
        if type(record["drafted_tokens"]) is not int or record["drafted_tokens"] < 1:
            raise ValueError("drafted_tokens must be positive")
        accepted = record["accepted_draft_tokens"]
        if (
            type(accepted) is not int
            or accepted < 0
            or accepted > record["drafted_tokens"]
        ):
            raise ValueError(
                "accepted_draft_tokens must be between zero and drafted_tokens"
            )
        if (
            type(record["target_forward_calls"]) is not int
            or record["target_forward_calls"] < 1
        ):
            raise ValueError("target_forward_calls must be positive")
        if record["outputs_match"] not in (True, False, None):
            raise ValueError("outputs_match must be true, false or null")
        if record["outputs_match"] is None:
            decision = "inconclusive"
        elif not record["outputs_match"] or speculative >= baseline:
            decision = "rejected"
        else:
            decision = "accepted"
        results.append(
            {
                "workload_key": record["workload_key"],
                "draft_acceptance_rate": accepted / record["drafted_tokens"],
                "accepted_draft_tokens_per_target_call": accepted
                / record["target_forward_calls"],
                "end_to_end_speedup": baseline / speculative,
                "cost_accounting": "speculative_ms_must_include_draft_target_verification_and_overhead",
                "outputs_match": record["outputs_match"],
                "decision": decision,
            }
        )
    return {"record_count": len(results), "records": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    try:
        result = summarize_speculative(json.loads(args.records.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid speculative records: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
