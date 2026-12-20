"""Collect and inspect MoE torch_npu Level1 traces separately from timing."""

import argparse
import json
import os
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from autoresearch.ascend_hccl import verify_exchange
from autoresearch.ascend_migration import input_digest, splits
from autoresearch.ascend_moe import prepare_forward, sync_points, validate_workload
from autoresearch.common.json_io import read_json
from autoresearch.common.validation import finite_number


def trace_steps(events, steps):
    """Parse local microseconds. Do not align host clocks across workers."""
    prefixes = (
        "moe_step_",
        "end_sync",
        "AscendCL@aclrtSynchronize",
        "hcom_alltoallv_",
        "hcom_allReduce_",
        "aclnnMatmul_",
        "aclnnAdd_",
        "c10d::alltoall_base_",
    )
    selected = []
    for event in events:
        if event["ph"] != "X" or not event["name"].startswith(prefixes):
            continue
        # ts is an epoch in microseconds with a fractional part in this schema.
        start = Decimal(str(event["ts"]))
        if not start.is_finite():
            raise ValueError("invalid trace timestamp")
        duration = Decimal(str(finite_number(event["dur"], "duration")))
        selected.append((start, start + duration, event["name"]))
    windows = []
    barriers = []
    for start, end, name in sorted(selected):
        if name.startswith("AscendCL@aclrtSynchronize"):
            if windows and start >= windows[-1][0] and end <= windows[-1][1]:
                windows[-1][2].setdefault("runtime", []).append((start, end))
        elif name.startswith("hcom_allReduce_"):
            barriers.append((start, end))
        elif name.startswith("moe_step_"):
            if name != f"moe_step_{len(windows)}" or (
                windows and start < windows[-1][1]
            ):
                raise ValueError("invalid step order")
            windows.append((start, end, {}))
        else:
            if not windows or end > windows[-1][1]:
                raise ValueError(f"event outside step: {name}")
            key = next(p for p in prefixes if name.startswith(p))
            windows[-1][2].setdefault(key, []).append((start, end))
    if len(windows) != steps or len(barriers) != steps:
        raise ValueError("incomplete profiler steps")

    rows = []
    previous = None
    for index, (start, end, ops) in enumerate(windows):
        barrier_start, barrier_end = barriers[index]
        if barrier_end > start or (previous is not None and barrier_start < previous):
            raise ValueError(f"misaligned barrier in step {index}")
        calls = ops.get("c10d::alltoall_base_", [])
        if (
            len(ops.get("hcom_alltoallv_", [])) != 2
            or len(ops.get("aclnnMatmul_", [])) != 1
            or len(ops.get("aclnnAdd_", [])) not in (1, 2)
            or len(ops.get("end_sync", [])) != 1
            or len(calls) not in (0, 2)
        ):
            raise ValueError(f"incomplete or duplicate events in step {index}")
        (a, b), (c, d) = ops["hcom_alltoallv_"]
        mm_start, mm_end = ops["aclnnMatmul_"][0]
        add_start, add_end = ops["aclnnAdd_"][-1]
        sync_start, sync_end = ops["end_sync"][0]
        if not b <= mm_start <= mm_end <= c or d > add_start:
            raise ValueError(f"inconsistent device order in step {index}")
        runtime = [
            (x, y)
            for x, y in ops.get("runtime", [])
            if sync_start <= x and y <= sync_end
        ]
        # Measure only the portion of the runtime call after the final device Add.
        # Nested API events can cover the same wait. Count their union once.
        cursor = add_end
        tail = Decimal(0)
        for x, y in runtime:
            tail += max(0, y - max(x, cursor))
            cursor = max(cursor, y)
        rows.append(
            {
                "step": index,
                "span_us": float(end - start),
                "barrier_to_step_us": float(start - barrier_end),
                "before_dispatch_us": float(a - start),
                "dispatch_us": float(b - a),
                "between_us": float(c - b),
                "matmul_us": float(mm_end - mm_start),
                "return_us": float(d - c),
                "combine_us": float(add_end - d),
                "host_after_add_us": float(end - add_end),
                "runtime_after_add_us": float(tail) if runtime else None,
                "before_sync_us": float(max(0, sync_start - add_end)),
                "after_sync_us": float(end - max(sync_end, add_end)),
                "sync_outside_runtime_us": float(
                    max(0, sync_end - max(sync_start, add_end)) - tail
                )
                if runtime
                else None,
                "sync_us": float(sync_end - sync_start),
                "max_host_alltoall_us": max(
                    (float(y - x) for x, y in calls), default=None
                ),
            }
        )
        previous = end
    return rows


def collect(plan, rank, device, gather):
    import torch
    import torch.distributed as dist
    from torch_npu import profiler

    output = Path(plan["trace_dir"]) / f"rank{rank}"
    output.mkdir(parents=True, exist_ok=False)
    opts = plan["moe"]
    forward, correct, _ = prepare_forward(plan, rank, device, dist.all_to_all_single)
    ready, sync = sync_points(opts)
    errors = 0
    for index in range(opts["warmup"]):
        dist.barrier()
        errors += not correct(forward(index % 257), index % 257)
    steps = opts["steps"]
    with profiler.profile(
        experimental_config=profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level1
        ),
        schedule=profiler.schedule(wait=0, warmup=1, active=steps, repeat=1),
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        on_trace_ready=profiler.tensorboard_trace_handler(
            str(output), worker_name=f"worker{rank}"
        ),
    ) as prof:
        for index in range(-1, steps):
            tag = (index + opts["warmup"] + 1) % 257
            ready()
            with torch.autograd.profiler.record_function(f"moe_step_{index}"):
                value = forward(tag)
                with torch.autograd.profiler.record_function("end_sync"):
                    sync()
            errors += not correct(value, tag)
            del value
            prof.step()
    if any(row[0] for row in gather([errors])):
        return {"status": "failed", "reason": "MoE output mismatch"}
    metadata = {"rank": rank, "input_sha256": plan["profile_sha256"]}
    (output / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return {"status": "passed", "trace_dir": plan["trace_dir"]}


def analyze(plan):
    ranks = []
    root = Path(plan["trace_dir"])
    for rank in range(len(plan["send"])):
        directory = root / f"rank{rank}"
        if read_json(directory / "metadata.json") != {
            "rank": rank,
            "input_sha256": plan["profile_sha256"],
        }:
            raise ValueError(f"rank {rank}: mismatched profile metadata")
        files = list(directory.glob("*/ASCEND_PROFILER_OUTPUT/trace_view.json"))
        if len(files) != 1:
            raise ValueError(f"rank {rank}: expected exactly one trace")
        try:
            rows = trace_steps(read_json(files[0]), plan["moe"]["steps"])
        except ValueError as exc:
            raise ValueError(f"rank {rank}: {exc}") from exc
        eager = plan["moe"].get("execution", "eager") == "eager"
        if any((row["max_host_alltoall_us"] is not None) != eager for row in rows):
            raise ValueError(f"rank {rank}: unexpected eager host calls")
        ranks.append({"rank": rank, "source": str(files[0]), "steps": rows})
    return {"status": "passed", "ranks": ranks}


def run(action, config, output):
    if config["mode"] != "hccl":
        raise ValueError("profiling requires hccl mode")
    plan = splits(config["send"], config["hidden"], nodes=config.get("nodes", 1))
    plan.update(
        mode="hccl",
        moe=config["moe"],
        trace_dir=str(output),
        profile_sha256=input_digest(config),
    )
    validate_workload(plan, plan["moe"])
    if plan["moe"].get("windows", 1) != 1:
        raise ValueError("profiling requires a single window")
    if plan["moe"]["soak_seconds"]:
        raise ValueError("profiling requires soak_seconds=0")
    if action == "collect":
        result = verify_exchange(plan, workload=collect)
    elif action == "analyze":
        result = analyze(plan)
    else:
        raise ValueError("invalid profiler action")
    return {"phase": action, "input_sha256": plan["profile_sha256"], **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["collect", "analyze"])
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        result = run(args.action, read_json(args.config), args.output)
        if args.action == "analyze" or int(os.getenv("RANK", "0")) == 0:
            print(json.dumps(result, allow_nan=False))
        return {"passed": 0, "failed": 1, "not_run": 2}[result["status"]]
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        InvalidOperation,
        RuntimeError,
        ImportError,
    ) as exc:
        print(f"ascend_moe_profile: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
