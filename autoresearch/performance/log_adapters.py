"""Convert versioned, anonymized structured exports to sweep inputs."""

import math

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
    first_step = min(steps)
    for step, ranks in sorted(steps.items()):
        if step != first_step + len(updates):
            raise ValueError(f"Missing step before {step}")
        if len(ranks) != world:
            raise ValueError(f"Missing rank at step {step}")
        tokens = {
            nonnegative_integer(
                r["global_effective_tokens"], "global_effective_tokens", positive=True
            )
            for r in ranks.values()
        }
        # Preserve integer identity above 2**53 when checking replicated work.
        for row in ranks.values():
            finite_number(row["global_model_flops"], "global_model_flops")
        flops = {r["global_model_flops"] for r in ranks.values()}
        if len(tokens) != 1 or len(flops) != 1:
            raise ValueError(f"Inconsistent global work at step {step}")
        updates.append(
            {
                "update_id": str(step),
                "effective_tokens": tokens.pop(),
                "theoretical_model_flops": flops.pop(),
                "rank_seconds": [
                    finite_number(
                        finite_number(ranks[i]["duration_ms"], "duration_ms") / 1000,
                        "rank seconds",
                    )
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
        "wall_seconds": math.fsum(max(u["rank_seconds"]) for u in updates),
        "peak_memory_bytes": max(row["peak_bytes"] for row in spec["records"]),
        "effective_tokens": sum(u["effective_tokens"] for u in updates),
    }


def request_records(spec):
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
                None
                if value is None
                else finite_number(value, key, allow_zero=key == "ttft") * 1000
            )
        requests.append(request)
    return requests, window


def serving_log(spec):
    requests, window = request_records(spec)
    summary = summarize_requests(requests, window, dict.fromkeys(SLO_FIELDS))
    return {
        "window_seconds": window,
        "requests": requests,
        "output_tokens": summary["output_tokens"],
        "failed_or_timeout_requests": summary["failed_or_timeout_requests"],
    }


def read_progress(lines):
    """Read HyperParallel's detailed callback fields, ignoring rounded tqdm text."""
    rows = []
    fields = {
        "performance/step_time": "seconds",
        "performance/tokens_per_second": "reported_rate",
        "training/total_loss": "loss",
        "training/grad_norm": "grad_norm",
        "memory/device_max_allocated_gb": "allocated_gib",
        "memory/device_max_reserved_gb": "reserved_gib",
    }
    for number, line in enumerate(lines, 1):
        if "data/step_tokens=" not in line and "| step=" not in line:
            continue
        data = {}
        for word in line.rsplit("|", 1)[-1].split():
            name, sep, value = word.partition("=")
            if sep and name in (*fields, "step", "data/step_tokens"):
                if name in data:
                    raise ValueError(f"Duplicate {name} on line {number}")
                data[name] = value
        exact_fields(
            data, {*fields, "step", "data/step_tokens"}, f"progress line {number}"
        )
        step = nonnegative_integer(int(data["step"]), "step")
        if rows and step != rows[-1]["step"] + 1:
            raise ValueError(f"Missing or repeated step before {step}")
        tokens = nonnegative_integer(
            int(data["data/step_tokens"]), "tokens", positive=True
        )
        row = {
            label: finite_number(
                float(data[key]), label, allow_zero=label in ("loss", "grad_norm")
            )
            for key, label in fields.items()
        }
        if row["allocated_gib"] > row["reserved_gib"]:
            raise ValueError("Allocated memory exceeds reserved memory")
        # Callback prints six significant digits for both operands.
        if not math.isclose(
            tokens / row["seconds"], row["reported_rate"], rel_tol=1e-5
        ):
            raise ValueError(f"Inconsistent throughput at step {step}")
        rows.append({"step": step, "tokens": tokens, **row})
    require_list_size(rows, "progress steps", 1)
    wall = math.fsum(row["seconds"] for row in rows)
    total = sum(row["tokens"] for row in rows)
    return {
        "steps": rows,
        "reported_tokens": total,
        "wall_seconds": wall,
        "tokens_per_second": total / wall,
        "peak_reserved_gib": max(row["reserved_gib"] for row in rows),
        "rank_coverage": "unknown",
    }


def audit_vllm(record):
    """Audit the vLLM bench serve detailed export without retaining prompts/errors."""
    arrays = ("output_lens", "ttfts", "itls", "errors")
    if (
        not isinstance(record, dict)
        or not {*arrays, "duration", "completed", "total_output_tokens"}
        <= record.keys()
    ):
        raise ValueError("Missing vLLM detailed fields")
    for key in arrays:
        require_list_size(record[key], key, 1)
    count = len(record["errors"])
    if any(len(record[k]) != count for k in arrays):
        raise ValueError("Mismatched request counts")
    duration = finite_number(record["duration"], "duration")
    tokens = completed = 0
    ttfts = []
    for length, first, gaps, error in zip(*(record[k] for k in arrays), strict=True):
        length = nonnegative_integer(length, "output_lens")
        if not isinstance(error, str) or not isinstance(gaps, list):
            raise ValueError("Invalid errors or itls")
        for gap in gaps:
            finite_number(gap, "itl", allow_zero=True)
        finite_number(first, "ttft", allow_zero=True)
        if error:
            if length:
                raise ValueError("Failed request with counted tokens")
            continue
        if first > duration:
            raise ValueError("TTFT exceeds benchmark duration")
        tokens += length
        completed += 1
        ttfts.append(first * 1000)
    if completed != nonnegative_integer(
        record["completed"], "completed"
    ) or tokens != nonnegative_integer(
        record["total_output_tokens"], "total_output_tokens"
    ):
        raise ValueError("Request details disagree with summary")
    return {
        "requests": count,
        "failed": count - completed,
        "completed": completed,
        "output_tokens": tokens,
        "output_tokens_per_second": tokens / duration,
        "mean_ttft_ms": math.fsum(ttfts) / completed if completed else None,
        "e2e_latency": "unknown",
    }
