"""Screen serving configurations on matched open-loop request replays."""

from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    required_text,
    unique_records,
)

from .requests import summarize_with_count


def screen_serving(spec: dict) -> dict:
    exact_fields(
        spec,
        {
            "workload_id",
            "slo",
            "target_rps",
            "max_failure_ratio",
            "min_attainment",
            "configs",
        },
        "Serving sweep",
    )
    required_text(spec["workload_id"], "workload_id")
    target = finite_number(spec["target_rps"], "target_rps")
    failure_limit = finite_number(
        spec["max_failure_ratio"], "max_failure_ratio", allow_zero=True
    )
    minimum = finite_number(spec["min_attainment"], "min_attainment")
    if failure_limit > 1 or minimum > 1:
        raise ValueError("Failure and attainment fractions cannot exceed 1")
    configs = []
    reference = None
    for config in unique_records(
        spec["configs"], {"label", "quality", "points"}, "Config", "label", minimum=2
    ):
        if config["quality"] not in ("passed", "failed", "unknown"):
            raise ValueError("Invalid quality status")
        reasons = (
            [] if config["quality"] == "passed" else ["quality_" + config["quality"]]
        )
        replay = {}
        points = []
        target_goodput = None
        fields = {"replay_id", "arrival_rate_rps", "window_seconds", "requests"}
        for point in unique_records(
            config["points"], fields, "Point", "replay_id", minimum=2
        ):
            rate = finite_number(point["arrival_rate_rps"], "arrival_rate_rps")
            if rate in replay:
                raise ValueError("Duplicate arrival rate")
            requests = point["requests"]
            summary, passed = summarize_with_count(
                requests, point["window_seconds"], spec["slo"]
            )
            if all(value is None for value in summary["slo"].values()):
                raise ValueError("At least one SLO must be enabled")
            replay[rate] = (
                point["replay_id"],
                frozenset(r["request_id"] for r in requests),
            )
            goodput = summary["goodput_requests_per_second"]
            if rate == target:
                target_goodput = goodput
            count = summary["request_count"]
            failures = summary["failed_or_timeout_requests"] / count
            attainment = passed / count
            if failures > failure_limit:
                reasons.append(f"failure_ratio@{rate}")
            if attainment < minimum:
                reasons.append(f"attainment@{rate}")
            points.append(
                {
                    "replay_id": point["replay_id"],
                    "arrival_rate_rps": rate,
                    "failure_ratio": failures,
                    "attainment": attainment,
                    "summary": summary,
                }
            )
        if target_goodput is None:
            raise ValueError("target_rps must be an observed point")
        if reference is None:
            reference = replay
        elif replay != reference:
            raise ValueError(
                "Configurations must match arrival rates, replay IDs and request IDs"
            )
        configs.append(
            {
                "label": config["label"],
                "blocked_by": reasons,
                "target_goodput_rps": target_goodput,
                "points": sorted(points, key=lambda p: p["arrival_rate_rps"]),
            }
        )
    eligible = [config for config in configs if not config["blocked_by"]]
    eligible.sort(key=lambda config: (-config["target_goodput_rps"], config["label"]))
    return {
        "workload_id": spec["workload_id"],
        "target_rps": target,
        "configs": configs,
        "retest_order": [c["label"] for c in eligible],
        "selection": "all_points_gated_ranked_by_observed_target_goodput",
    }
