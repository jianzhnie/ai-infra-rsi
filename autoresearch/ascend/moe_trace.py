"""Collect and analyze torch_npu Level1 traces outside benchmark windows."""

import json
import secrets
from pathlib import Path

from .moe_events import trace_steps as trace_steps
from .moe_manifest import analyze as analyze


def collect(plan, rank, device, gather):
    import torch
    import torch.distributed as dist
    from torch_npu import profiler

    from .moe_forward import prepare_forward, sync_points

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
    # Piggyback a launch identifier on the existing post-profile check.
    workers = gather([errors, *secrets.token_bytes(16)])
    if any(row[0] for row in workers):
        return {"status": "failed", "reason": "MoE output mismatch"}
    metadata = {
        "rank": rank,
        "capture_id": bytes(workers[0][1:]).hex(),
        "input_sha256": plan["profile_sha256"],
    }
    (output / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return {"status": "passed", "trace_dir": plan["trace_dir"]}
