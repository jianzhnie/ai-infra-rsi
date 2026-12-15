"""Summarize expert and owning-rank token skew from existing MoE records."""

import argparse
import json
import math
import sys
from pathlib import Path

if __package__:
    from autoresearch.performance.percentiles import linear_percentile
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autoresearch.performance.percentiles import linear_percentile

RECORD_FIELDS = {"expert", "rank", "node", "tokens"}


def _distribution(values: list[int]) -> dict:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    maximum = max(values)
    return {
        "count": len(values),
        "total_tokens": sum(values),
        "mean_tokens": mean,
        "p95_tokens": linear_percentile(values, 0.95),
        "max_tokens": maximum,
        "max_over_mean": maximum / mean if mean else None,
        "coefficient_of_variation": math.sqrt(variance) / mean if mean else None,
    }


def summarize_load(records: list[dict]) -> dict:
    if not isinstance(records, list) or len(records) < 2:
        raise ValueError("MoE load analysis requires at least two experts")
    experts = set()
    rank_tokens = {}
    node_tokens = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != RECORD_FIELDS:
            raise ValueError("MoE load record has missing or unknown fields")
        for field in ("expert", "rank", "tokens"):
            if type(record[field]) is not int or record[field] < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if not isinstance(record["node"], str) or not record["node"].strip():
            raise ValueError("node is required")
        if record["expert"] in experts:
            raise ValueError("Each expert must have exactly one owning record")
        experts.add(record["expert"])
        rank_tokens[record["rank"]] = (
            rank_tokens.get(record["rank"], 0) + record["tokens"]
        )
        node_tokens[record["node"]] = (
            node_tokens.get(record["node"], 0) + record["tokens"]
        )
    expert_values = [record["tokens"] for record in records]
    return {
        "token_accounting": "post_routing_tokens_before_capacity_drop",
        "total_tokens": sum(expert_values),
        "experts": _distribution(expert_values),
        "ranks": _distribution(list(rank_tokens.values())),
        "nodes": [
            {"node": node, "tokens": tokens}
            for node, tokens in sorted(node_tokens.items())
        ],
        "hottest_experts": [
            {
                "expert": record["expert"],
                "rank": record["rank"],
                "tokens": record["tokens"],
            }
            for record in sorted(
                records, key=lambda item: (-item["tokens"], item["expert"])
            )[:5]
        ],
        "cross_node_traffic": "unknown_requires_source_rank_records",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="JSON array of expert token records")
    args = parser.parse_args()
    try:
        result = summarize_load(json.loads(args.records.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid MoE load records: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
