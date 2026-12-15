"""Summarize context-parallel query and causal-work skew without validating masks."""

import argparse
import json
from pathlib import Path

RANK_FIELDS = {"rank", "query_tokens", "key_tokens", "causal_work_units"}


def summarize_context_parallel(record: dict) -> dict:
    if not isinstance(record, dict) or set(record) != {
        "sequence_tokens",
        "cp_size",
        "ranks",
    }:
        raise ValueError("CP input requires sequence_tokens, cp_size and ranks")
    for field in ("sequence_tokens", "cp_size"):
        if type(record[field]) is not int or record[field] < 1:
            raise ValueError(f"{field} must be a positive integer")
    ranks = record["ranks"]
    if not isinstance(ranks, list) or len(ranks) != record["cp_size"]:
        raise ValueError("ranks must contain exactly one record per CP rank")
    identifiers = set()
    query_total = 0
    work_values = []
    for rank in ranks:
        if not isinstance(rank, dict) or set(rank) != RANK_FIELDS:
            raise ValueError("CP rank has missing or unknown fields")
        for field in RANK_FIELDS:
            if type(rank[field]) is not int or rank[field] < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if rank["rank"] in identifiers:
            raise ValueError("Duplicate CP rank")
        identifiers.add(rank["rank"])
        if rank["query_tokens"] < 1 or rank["key_tokens"] < 1:
            raise ValueError("Each CP rank requires query and key tokens")
        query_total += rank["query_tokens"]
        work_values.append(rank["causal_work_units"])
    if identifiers != set(range(record["cp_size"])):
        raise ValueError("CP ranks must be numbered from zero to cp_size-1")
    if query_total != record["sequence_tokens"]:
        raise ValueError("query_tokens must sum to sequence_tokens")
    mean_work = sum(work_values) / len(work_values)
    return {
        "sequence_tokens": record["sequence_tokens"],
        "cp_size": record["cp_size"],
        "total_causal_work_units": sum(work_values),
        "work_max_over_mean": max(work_values) / mean_work if mean_work else None,
        "work_coefficient_of_variation": (
            (sum((value - mean_work) ** 2 for value in work_values) / len(work_values))
            ** 0.5
            / mean_work
            if mean_work
            else None
        ),
        "rank_work": [
            {"rank": rank["rank"], "causal_work_units": rank["causal_work_units"]}
            for rank in sorted(ranks, key=lambda item: item["rank"])
        ],
        "mask_position_correctness": "not_verified_by_statistics",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    try:
        result = summarize_context_parallel(json.loads(args.record.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid CP record: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
