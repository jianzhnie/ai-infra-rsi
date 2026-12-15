"""Summarize KV prefix hits and block allocation from existing request records."""

import argparse
import json
import math
from pathlib import Path

REQUEST_FIELDS = {
    "request_id",
    "prefix_tokens",
    "cached_prefix_tokens",
    "sequence_tokens",
    "allocated_blocks",
}


def summarize_kv_cache(record: dict) -> dict:
    if not isinstance(record, dict) or set(record) != {"block_size", "requests"}:
        raise ValueError("KV analysis requires block_size and requests")
    block_size = record["block_size"]
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    requests = record["requests"]
    if not isinstance(requests, list) or not requests:
        raise ValueError("KV analysis requires a nonempty request list")
    identifiers = set()
    prefix = cached = sequence = allocated_blocks = 0
    for request in requests:
        if not isinstance(request, dict) or set(request) != REQUEST_FIELDS:
            raise ValueError("KV request has missing or unknown fields")
        if (
            not isinstance(request["request_id"], str)
            or not request["request_id"].strip()
        ):
            raise ValueError("request_id is required")
        if request["request_id"] in identifiers:
            raise ValueError("Duplicate request_id")
        identifiers.add(request["request_id"])
        for field in REQUEST_FIELDS - {"request_id"}:
            if type(request[field]) is not int or request[field] < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if request["cached_prefix_tokens"] > request["prefix_tokens"]:
            raise ValueError("cached_prefix_tokens cannot exceed prefix_tokens")
        if request["prefix_tokens"] > request["sequence_tokens"]:
            raise ValueError("prefix_tokens cannot exceed sequence_tokens")
        if request["sequence_tokens"] < 1 or request["allocated_blocks"] < 1:
            raise ValueError("Requests require sequence tokens and allocated blocks")
        required_blocks = math.ceil(request["sequence_tokens"] / block_size)
        if request["allocated_blocks"] < required_blocks:
            raise ValueError("allocated_blocks cannot hold sequence_tokens")
        prefix += request["prefix_tokens"]
        cached += request["cached_prefix_tokens"]
        sequence += request["sequence_tokens"]
        allocated_blocks += request["allocated_blocks"]
    allocated_tokens = allocated_blocks * block_size
    return {
        "request_count": len(requests),
        "block_size": block_size,
        "prefix_tokens": prefix,
        "cached_prefix_tokens": cached,
        "prefix_hit_ratio": cached / prefix if prefix else None,
        "sequence_tokens": sequence,
        "allocated_blocks": allocated_blocks,
        "allocated_tokens": allocated_tokens,
        "unused_allocated_tokens": allocated_tokens - sequence,
        "block_utilization": sequence / allocated_tokens,
        "cache_correctness": "not_verified_by_statistics",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    try:
        result = summarize_kv_cache(json.loads(args.records.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid KV cache records: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
