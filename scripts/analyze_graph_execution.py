"""Compare eager and graph replay records without claiming end-to-end speedup."""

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
    "shape_key",
    "eager_ms",
    "replay_ms",
    "capture_ms",
    "fallback_count",
    "peak_eager_bytes",
    "peak_graph_bytes",
    "outputs_match",
}


def summarize_graph(records: list[dict]) -> dict:
    if not isinstance(records, list) or not records:
        raise ValueError("Graph analysis requires a nonempty record list")
    shapes = set()
    results = []
    for record in records:
        if not isinstance(record, dict) or set(record) != RECORD_FIELDS:
            raise ValueError("Graph record has missing or unknown fields")
        if not isinstance(record["shape_key"], str) or not record["shape_key"].strip():
            raise ValueError("shape_key is required")
        if record["shape_key"] in shapes:
            raise ValueError("Duplicate shape_key")
        shapes.add(record["shape_key"])
        eager = finite_number(record["eager_ms"], "eager_ms")
        replay = finite_number(record["replay_ms"], "replay_ms")
        capture = finite_number(record["capture_ms"], "capture_ms", allow_zero=True)
        if type(record["fallback_count"]) is not int or record["fallback_count"] < 0:
            raise ValueError("fallback_count must be a nonnegative integer")
        eager_bytes = finite_number(record["peak_eager_bytes"], "peak_eager_bytes")
        graph_bytes = finite_number(record["peak_graph_bytes"], "peak_graph_bytes")
        if record["outputs_match"] not in (True, False, None):
            raise ValueError("outputs_match must be true, false or null")
        if record["outputs_match"] is None:
            decision = "inconclusive"
        elif not record["outputs_match"] or replay >= eager:
            decision = "rejected"
        else:
            decision = "accepted"
        results.append(
            {
                "shape_key": record["shape_key"],
                "replay_speedup": eager / replay,
                "capture_ms": capture,
                "capture_amortization": "not_included_in_steady_state_speedup",
                "fallback_count": record["fallback_count"],
                "peak_memory_delta_bytes": graph_bytes - eager_bytes,
                "outputs_match": record["outputs_match"],
                "decision": decision,
            }
        )
    return {
        "scope": "shape_local_microbenchmark_not_end_to_end_acceptance",
        "record_count": len(results),
        "records": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    try:
        result = summarize_graph(json.loads(args.records.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid graph records: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
