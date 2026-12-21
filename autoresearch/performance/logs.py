"""Convert versioned, anonymized structured exports to sweep inputs."""

from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    nonnegative_integer,
    require_list_size,
    unique_records,
)

from .serving.requests import SLO_FIELDS, summarize_requests


def training_log(spec):
    exact_fields(spec, {"format", "world_size", "records"}, "training log")
    if spec["format"] != "hyperparallel-rank-v1":
        raise ValueError("Unknown training log format")
    world = nonnegative_integer(spec["world_size"], "world_size", positive=True)
    require_list_size(spec["records"], "records", 1)
    steps = {}
    fields = {
        "step",
        "rank",
        "duration_ms",
        "peak_bytes",
        "global_effective_tokens",
        "global_model_flops",
    }
    for record in spec["records"]:
        exact_fields(record, fields, "rank update")
        step = nonnegative_integer(record["step"], "step")
        rank = nonnegative_integer(record["rank"], "rank")
        ranks = steps.setdefault(step, {})
        if rank >= world or rank in ranks:
            raise ValueError(f"Invalid or duplicate rank {rank} at step {step}")
        ranks[rank] = record
    updates = []
    for step, ranks in sorted(steps.items()):
        if len(ranks) != world:
            raise ValueError(f"Missing rank at step {step}")
        tokens = {
            nonnegative_integer(
                r["global_effective_tokens"], "global_effective_tokens", positive=True
            )
            for r in ranks.values()
        }
        flops = {
            finite_number(r["global_model_flops"], "global_model_flops")
            for r in ranks.values()
        }
        if len(tokens) != 1 or len(flops) != 1:
            raise ValueError(f"Inconsistent global work at step {step}")
        updates.append(
            {
                "update_id": str(step),
                "effective_tokens": tokens.pop(),
                "theoretical_model_flops": flops.pop(),
                "rank_seconds": [
                    finite_number(ranks[i]["duration_ms"], "duration_ms") / 1000
                    for i in range(world)
                ],
                "max_rank_memory_gib": max(
                    nonnegative_integer(r["peak_bytes"], "peak_bytes", positive=True)
                    for r in ranks.values()
                )
                / 2**30,
            }
        )
    return {
        "updates": updates,
        "wall_seconds": sum(max(u["rank_seconds"]) for u in updates),
        "effective_tokens": sum(u["effective_tokens"] for u in updates),
    }


def serving_log(spec):
    exact_fields(spec, {"format", "window_seconds", "records"}, "serving log")
    if spec["format"] != "vllm-ascend-request-v1":
        raise ValueError("Unknown serving log format")
    window = finite_number(spec["window_seconds"], "window_seconds")
    requests = []
    fields = {
        "request_id",
        "status",
        "ttft_seconds",
        "latency_seconds",
        "output_tokens",
    }
    for row in unique_records(spec["records"], fields, "request", "request_id"):
        request = {key: row[key] for key in ("request_id", "status", "output_tokens")}
        for key in ("ttft", "latency"):
            value = row[key + "_seconds"]
            request[key + "_ms"] = (
                None if value is None else finite_number(value, key) * 1000
            )
        requests.append(request)
    summary = summarize_requests(requests, window, dict.fromkeys(SLO_FIELDS))
    return {
        "window_seconds": window,
        "requests": requests,
        "output_tokens": summary["output_tokens"],
        "failed_or_timeout_requests": summary["failed_or_timeout_requests"],
    }
