"""Compare hourly costs at measured serving points."""

from autoresearch.common.validation import (
    finite_number,
    nonnegative_integer,
    unique_records,
)

CAPACITY_POINT_FIELDS = {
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
    results = []
    for point in unique_records(
        points, CAPACITY_POINT_FIELDS, "Capacity point", "label"
    ):
        nonnegative_integer(point["device_count"], "device_count", positive=True)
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
