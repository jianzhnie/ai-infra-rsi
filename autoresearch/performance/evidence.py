"""Recompute one formal sample per complete, independently recorded window."""

from autoresearch.common.json_io import json_fingerprint
from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    nonnegative_integer,
    require_list_size,
    required_mapping,
    required_text,
    unique_identifiers,
    unique_records,
)

from . import moe_windows, rl
from .log_adapters import request_records, training_log
from .serving.sweep import evaluate_window, validate_policy

TRAINING = "hyperparallel-rank-v1"
SERVING = "vllm-ascend-request-v1"
RL = "rl-iteration-v1"


def validate_evidence(measurement: dict, objective: dict) -> str:
    """Validate even an empty transfer plan and return the required sample unit."""
    policy = required_mapping(measurement["evidence"], "measurement evidence")
    metric = objective["metric"]
    latency = metric == "latency"
    constraints = objective.get("constraints", [])
    supported = {metric}
    if policy.get("format") == moe_windows.FORMAT:
        moe_windows.validate_policy(measurement, objective)
        return "ms"
    if policy.get("format") == TRAINING:
        exact_fields(policy, {"format", "updates"}, "training evidence")
        updates = policy["updates"]
        require_list_size(updates, "planned updates", 1)
        previous = None
        for row in updates:
            exact_fields(
                row,
                {"step", "global_effective_tokens", "global_model_flops"},
                "planned update",
            )
            step = nonnegative_integer(row["step"], "step")
            if previous is not None and step != previous + 1:
                raise ValueError("Planned steps must be consecutive")
            previous = step
            nonnegative_integer(
                row["global_effective_tokens"], "global_effective_tokens", positive=True
            )
            finite_number(row["global_model_flops"], "global_model_flops")
        if latency and len(updates) != 1:
            raise ValueError("Caller latency requires one full update per window")
        boundary = "complete_optimizer_update"
        primary, unit = "effective_tokens_per_second", "tokens/s"
    elif policy.get("format") == RL:
        rl.validate_iteration_policy(policy)
        boundary = "complete_rl_iteration"
        primary, unit = "accepted_samples_per_second", "samples/s"
        if metric != primary:
            raise ValueError("RL evidence requires accepted_samples_per_second")
    elif policy.get("format") == SERVING:
        exact_fields(
            policy,
            {
                "format",
                "replay_id",
                "request_ids",
                "slo",
                "max_failure_ratio",
                "min_attainment",
                "max_p99_ms",
            },
            "serving evidence",
        )
        required_text(policy["replay_id"], "replay_id")
        unique_identifiers(policy["request_ids"], "request_ids")
        validate_policy(policy)
        finite_number(policy["max_p99_ms"], "max_p99_ms")
        boundary = "end_to_end_request" if latency else "request_window"
        primary, unit = "goodput", "requests/s"
    else:
        raise ValueError("Unknown raw evidence format")
    if measurement["boundary"] != boundary or metric not in (primary, "latency"):
        raise ValueError("Objective or boundary does not match raw evidence")
    if objective["direction"] != ("minimize" if latency else "maximize"):
        raise ValueError("Objective direction does not match raw evidence")
    if policy["format"] in (TRAINING, RL):
        supported.add("peak_memory_bytes")
        if not any(
            c["metric"] == "peak_memory_bytes" and c["op"] == "<=" for c in constraints
        ):
            raise ValueError("Training and RL evidence requires a peak memory limit")
    if any(c["metric"] not in supported for c in constraints):
        raise ValueError("Cannot compute constraint from raw evidence")
    return "ms" if latency else unit


def _training_window(log, policy, devices, latency):
    result = training_log(log)
    if log["world_size"] != devices:
        raise ValueError("Training world_size must match the environment")
    work = [
        {
            "step": int(u["update_id"]),
            "global_effective_tokens": u["effective_tokens"],
            "global_model_flops": u["theoretical_model_flops"],
        }
        for u in result.pop("updates")
    ]
    if work != policy["updates"]:
        raise ValueError("Training window differs from planned steps or global work")
    seconds = result["wall_seconds"]
    sample = seconds * 1000 if latency else result["effective_tokens"] / seconds
    return {**result, "sample": sample, "blocked_by": []}


def _serving_window(window, policy, latency):
    if window["replay_id"] != policy["replay_id"]:
        raise ValueError("Serving replay_id differs from plan")
    requests, seconds = request_records(window["log"])
    result = evaluate_window(requests, seconds, policy)
    if {r["request_id"] for r in requests} != set(policy["request_ids"]):
        raise ValueError("Serving request IDs differ from plan")
    summary = result.pop("summary")
    p99 = summary["latency_ms"]["p99"]
    if p99 is None or p99 > policy["max_p99_ms"]:
        result["blocked_by"].append("p99_latency")
    if latency and p99 is None:
        raise ValueError("No completed request for caller latency")
    return {
        **result,
        "wall_seconds": seconds,
        "request_count": summary["request_count"],
        "latency_p99_ms": p99,
        "sample": p99 if latency else summary["goodput_requests_per_second"],
    }


def recompute_windows(
    raw: dict, policy: dict, devices: int, metric: str
) -> tuple[dict, list]:
    """Return ordinary benchmark inputs plus receipts without copying request data."""
    exact_fields(raw, {"unit", "windows"}, "window raw_metrics")
    fields = {"artifact_id", "log"}
    kind = policy["format"]
    if policy["format"] == SERVING:
        fields.add("replay_id")
    receipts = []
    latency = metric == "latency"
    for window in unique_records(raw["windows"], fields, "window", "artifact_id"):
        log = window["log"]
        if kind == TRAINING:
            result = _training_window(log, policy, devices, latency)
        elif kind == RL:
            result = rl.review_iteration_window(log, policy, devices)
        elif kind == moe_windows.FORMAT:
            result = moe_windows.launch(log, policy, devices)
        else:
            result = _serving_window(window, policy, latency)
        receipts.append(
            {
                "artifact_id": window["artifact_id"],
                "log_sha256": json_fingerprint(log),
                **result,
            }
        )
    constraints = {}
    if kind in (TRAINING, RL):
        constraints["peak_memory_bytes"] = max(r["peak_memory_bytes"] for r in receipts)
    return {
        "unit": raw["unit"],
        "samples": [r["sample"] for r in receipts],
        "constraint_metrics": constraints,
    }, receipts
