"""Select a measured serving configuration for a goodput target and cost model."""

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from autoresearch.performance.numbers import finite_number
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autoresearch.performance.numbers import finite_number

POINT_FIELDS = {
    "label",
    "device_count",
    "cost_per_device_hour",
    "goodput_requests_per_second",
    "output_tokens_per_second",
}


def select_capacity(record: dict) -> dict:
    if not isinstance(record, dict) or set(record) != {"target_goodput_rps", "points"}:
        raise ValueError("Capacity input requires target_goodput_rps and points")
    target = finite_number(record["target_goodput_rps"], "target_goodput_rps")
    points = record["points"]
    if not isinstance(points, list) or not points:
        raise ValueError("Capacity analysis requires measured points")
    labels = set()
    results = []
    for point in points:
        if not isinstance(point, dict) or set(point) != POINT_FIELDS:
            raise ValueError("Capacity point has missing or unknown fields")
        if not isinstance(point["label"], str) or not point["label"].strip():
            raise ValueError("Capacity label is required")
        if point["label"] in labels:
            raise ValueError("Duplicate capacity label")
        labels.add(point["label"])
        if type(point["device_count"]) is not int or point["device_count"] < 1:
            raise ValueError("device_count must be positive")
        cost = finite_number(
            point["cost_per_device_hour"], "cost_per_device_hour", allow_zero=True
        )
        goodput = finite_number(
            point["goodput_requests_per_second"], "goodput", allow_zero=True
        )
        output = finite_number(
            point["output_tokens_per_second"], "output_tokens_per_second"
        )
        hourly_cost = point["device_count"] * cost
        results.append(
            {
                "label": point["label"],
                "device_count": point["device_count"],
                "hourly_cost": hourly_cost,
                "goodput_requests_per_second": goodput,
                "goodput_per_device": goodput / point["device_count"],
                "cost_per_million_output_tokens": hourly_cost
                * 1_000_000
                / (output * 3600),
                "meets_target": goodput >= target,
            }
        )
    feasible = [point for point in results if point["meets_target"]]
    best = (
        min(
            feasible,
            key=lambda point: (
                point["hourly_cost"],
                point["device_count"],
                point["label"],
            ),
        )
        if feasible
        else None
    )
    return {
        "selection": "lowest_cost_measured_point_not_capacity_extrapolation",
        "target_goodput_rps": target,
        "selected_label": best["label"] if best else None,
        "status": "selected" if best else "no_measured_point_meets_target",
        "points": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    try:
        result = select_capacity(json.loads(args.record.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid capacity record: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
