"""Fixed or rotating top-2 MoE forward benchmark and checked HCCL soak."""

import json
import math
import sys
import time

from autoresearch.common.stats import linear_percentile
from autoresearch.common.validation import exact_fields, nonnegative_integer


def validate_workload(plan, options):
    limits = {
        "warmup": (1, 1000),
        "steps": (3, 10000),
        "soak_seconds": (0, 86400),
        "max_growth_bytes": (0, 2**63 - 1),
    }
    if isinstance(options, dict) and "windows" in options:
        limits["windows"] = (1, 6)
    fields = set(limits)
    if isinstance(options, dict) and "execution" in options:
        fields.add("execution")
        if options["execution"] not in ("eager", "graph", "graph_counter"):
            raise ValueError("moe execution must be eager, graph or graph_counter")
    for key, choices in (
        ("routing", ("fixed", "rotate")),
        ("sync", ("device", "stream", "reduce")),
    ):
        if isinstance(options, dict) and key in options:
            fields.add(key)
            if options[key] not in choices:
                raise ValueError(f"invalid moe {key}")
    exact_fields(options, fields, "moe")
    for key, (low, high) in limits.items():
        if not low <= nonnegative_integer(options[key], key) <= high:
            raise ValueError(f"{key} must be in [{low}, {high}]")
    if options.get("routing") == "rotate":
        route_plans({**plan, "moe": options})
    if options.get("windows", 1) > 1 and options["soak_seconds"]:
        raise ValueError("multiple windows require a separate soak")
    if plan["mode"] != "hccl" or plan["hidden"] > 1024:
        raise ValueError("moe requires hccl mode and hidden <= 1024")
    for row in plan["send"]:
        slots = sum(row)
        if not slots or slots % 2 or 2 * max(row) > slots:
            raise ValueError(
                "top-2 requires even positive slots and distinct experts per token"
            )
    if any(not sum(row) for row in plan["recv"]):
        raise ValueError("moe requires at least one slot per expert")


def summarize_times(rank_us, tokens):
    if not rank_us or len(rank_us[0]) < 3 or any(min(row) <= 0 for row in rank_us):
        raise ValueError("expected at least three positive samples per rank")
    steps = [max(samples) / 1000 for samples in zip(*rank_us, strict=True)]
    return {
        "rank_us": rank_us,
        "step_ms": steps,
        "p50_ms": linear_percentile(steps, 0.5),
        "p99_ms": linear_percentile(steps, 0.99),
        "max_ms": max(steps),
        "tokens_per_step": tokens,
        "tokens_per_second": tokens * len(steps) * 1000 / math.fsum(steps),
    }


def make_forward(plan, rank, device, exchange):
    """Pair sorted slot i with i+tokens. Each destination owns one expert."""
    import torch

    hidden = plan["hidden"]
    send, recv = plan["send"][rank], plan["recv"][rank]
    tokens = sum(send) // 2

    def signs(rows, seed):
        return (
            torch.randint(
                0, 2, (rows, hidden), generator=torch.Generator().manual_seed(seed)
            ).float()
            * 2
            - 1
        )

    x = signs(tokens, 0)
    x += rank
    # A CPU oracle evaluates each token's two chosen experts without communication.
    # Integer inputs and quarter weights keep FP32 results exactly representable.
    expected = torch.zeros_like(x)
    slope = torch.zeros_like(x)
    start = 0
    for expert, count in enumerate(send):
        end = start + count
        if count:
            weight = signs(hidden, expert + 1)
            for offset, scale in ((0, 0.25), (tokens, 0.75)):
                lo, hi = max(0, start - offset), min(tokens, end - offset)
                if lo < hi:
                    expected[lo:hi] += (x[lo:hi] @ weight) * scale
                    slope[lo:hi] += weight.sum(0) * scale
        start = end
    source = x.to(device)
    weight = signs(hidden, rank + 1).to(device)
    received = torch.empty((sum(recv), hidden), device=device, dtype=torch.float32)
    returned = torch.empty((sum(send), hidden), device=device, dtype=torch.float32)

    def forward(tag):
        current = source + tag
        packed = torch.cat((current, current))
        exchange(received, packed, recv, send)
        projected = received @ weight
        exchange(returned, projected, send, recv)
        return returned[:tokens] * 0.25 + returned[tokens:] * 0.75

    def correct(output, tag):
        return torch.equal(output.cpu(), expected + slope * tag)

    return forward, correct


def capture_forward(forward, device, stride=0):
    """The caller retains forward and its static buffers until the last replay."""
    import torch

    tag = torch.zeros(1, device=device, dtype=torch.float32)
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        # Initialize the communicator and tensor-tag kernels outside capture.
        for _ in range(5):
            forward(tag)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        start = time.perf_counter_ns()
        with torch.npu.graph(graph, stream=stream):
            if stride:
                tag.add_(stride).remainder_(257)
            output = forward(tag)
        stream.synchronize()
        capture_us = (time.perf_counter_ns() - start) // 1000

    previous = None

    def replay(value):
        nonlocal previous
        # Each graph sees every stride-th tag. Seed it at startup or a phase reset.
        if not stride or previous is None or value != (previous + stride) % 257:
            tag.fill_((value - stride) % 257)
        previous = value
        graph.replay()
        return output

    return replay, capture_us


def route_plans(plan):
    if plan["moe"].get("routing") != "rotate":
        return [plan]
    from autoresearch.ascend_migration import splits

    send = plan["send"]
    half = len(send) // 2
    shifted = [row[half:] + row[:half] for row in send]
    if shifted == send:
        raise ValueError("rotate requires distinct routing matrices")
    other = splits(shifted, plan["hidden"], nodes=plan["nodes"])
    if other["cross_node_rows"] != plan["cross_node_rows"]:
        raise ValueError("rotate requires equal cross-node traffic")
    return [plan, other]


def prepare_forward(plan, rank, device, exchange):
    routes = []
    total = 0
    layouts = route_plans(plan)
    for layout in layouts:
        eager, check = make_forward(layout, rank, device, exchange)
        run = eager
        if plan["moe"].get("execution") in ("graph", "graph_counter"):
            run, cost = capture_forward(
                eager,
                device,
                len(layouts) if plan["moe"]["execution"] == "graph_counter" else 0,
            )
            total += cost
        # Keep both graphs' static tensors alive and isolated.
        routes.append((run, check, eager))
    index = -1

    def forward(tag):
        nonlocal index
        index = (index + 1) % len(routes)
        return routes[index][0](tag)

    def correct(value, tag):
        return routes[index][1](value, tag)

    return forward, correct, total


def sync_points(opts):
    import torch
    import torch.distributed as dist

    if opts.get("sync") == "reduce":
        # A persistent zero avoids overflow and allocation inside the step loop.
        token = torch.zeros(1, device="npu", dtype=torch.int32)
        sync = torch.npu.current_stream().synchronize

        def ready():
            dist.all_reduce(token)
            sync()
    elif opts.get("sync") == "stream":
        sync = torch.npu.current_stream().synchronize

        def ready():
            dist.barrier(async_op=True).wait()
            sync()
    else:
        sync = torch.npu.synchronize

        def ready():
            dist.barrier()
            sync()

    return ready, sync


RESOURCE_FIELDS = ("capture_us", "peak_allocated_kib", "peak_reserved_kib")


def resource_maxima(windows):
    return {
        field: [
            max(values) for values in zip(*(w[field] for w in windows), strict=True)
        ]
        for field in RESOURCE_FIELDS
    }


def merge_windows(windows):
    # Percentiles are nonlinear. Rebuild the step maxima from the ordered samples.
    first = windows[0]
    samples = [
        [sample for segment in row for sample in segment]
        for row in zip(*(p["rank_us"] for p in windows), strict=True)
    ]
    return {
        **first,
        **summarize_times(samples, first["tokens_per_step"]),
        **resource_maxima(windows),
        "window_resources": [{key: p[key] for key in RESOURCE_FIELDS} for p in windows],
    }


def benchmark(plan, rank, device, gather):
    count = plan["moe"].get("windows", 1)
    if count == 1:
        return measure_window(plan, rank, device, gather)
    windows = []
    for index in range(count):
        result = measure_window(plan, rank, device, gather)
        if result["status"] != "passed":
            return {**result, "failed_window": index + 1}
        if rank == 0:
            windows.append(result["performance"])
    if rank != 0:
        return {"status": "passed"}
    return {"status": "passed", "performance": merge_windows(windows)}


def measure_window(plan, rank, device, gather):
    import torch
    import torch.distributed as dist

    opts = plan["moe"]
    torch.npu.reset_peak_memory_stats()
    forward, correct, capture_us = prepare_forward(
        plan, rank, device, dist.all_to_all_single
    )
    ready, sync = sync_points(opts)
    execution = opts.get("execution", "eager")
    local_us = []
    first_error = 0
    total = opts["warmup"] + opts["steps"]
    for step in range(1, total + 1):
        tag = step % 257
        ready()
        start = time.perf_counter_ns()
        output = forward(tag)
        sync()
        elapsed = (time.perf_counter_ns() - start) // 1000
        if not correct(output, tag) and not first_error:
            first_error = step
        del output
        if step > opts["warmup"]:
            local_us.append(elapsed)
    errors = [row[0] for row in gather([first_error])]
    if any(errors):
        return {
            "status": "failed",
            "reason": "MoE output mismatch",
            "first_error_steps": errors,
        }
    tokens = sum(map(sum, plan["send"])) // 2
    perf = summarize_times(gather(local_us), tokens)
    resources = gather(
        [
            capture_us,
            torch.npu.max_memory_allocated() // 1024,
            torch.npu.max_memory_reserved() // 1024,
        ]
    )
    perf.update(
        execution=execution,
        capture_us=[r[0] for r in resources],
        peak_allocated_kib=[r[1] for r in resources],
        peak_reserved_kib=[r[2] for r in resources],
        dtype="float32",
        cross_node_bytes_per_step=2 * plan["cross_node_rows"] * plan["hidden"] * 4,
    )
    result = {"status": "passed", "performance": perf}
    if opts["soak_seconds"]:
        soak = run_soak(opts, rank, forward, correct, gather)
        result["soak"] = soak
        if soak["reason"]:
            result.update(status="failed", reason=soak["reason"])
    return result


def run_soak(opts, rank, forward, correct, gather):
    import torch

    # All workers check progress at the same step. Never leave a collective
    # independently on a local clock, memory threshold or numerical mismatch.
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    exercise_sync = opts.get("sync") == "reduce"
    if exercise_sync:
        ready, sync = sync_points(opts)
    initial = torch.npu.memory_allocated()
    start = time.monotonic()
    step = first_error = last_log_ms = 0
    growth = 0
    while True:
        for _ in range(100):
            step += 1
            tag = step % 257
            if exercise_sync:
                ready()
            output = forward(tag)
            if exercise_sync:
                sync()
            if not correct(output, tag) and not first_error:
                first_error = step
            del output
        growth = max(growth, torch.npu.memory_allocated() - initial)
        ms = int((time.monotonic() - start) * 1000)
        rows = gather(
            [
                ms,
                first_error,
                growth // 1024,
                torch.npu.max_memory_allocated() // 1024,
                torch.npu.memory_reserved() // 1024,
                int(growth > opts["max_growth_bytes"]),
            ]
        )
        elapsed = min(row[0] for row in rows)
        reason = ""
        if any(row[1] for row in rows):
            reason = "soak output mismatch"
        elif any(row[5] for row in rows):
            reason = "soak allocated memory growth exceeded budget"
        done = bool(reason) or elapsed >= opts["soak_seconds"] * 1000
        if rank == 0 and (done or elapsed - last_log_ms >= 10000):
            print(
                json.dumps(
                    {
                        "phase": "soak",
                        "steps": step,
                        "elapsed_ms": elapsed,
                        "growth_kib": max(r[2] for r in rows),
                        "reason": reason,
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
            last_log_ms = elapsed
        if done:
            return {
                "steps": step,
                "elapsed_ms": elapsed,
                "reason": reason,
                "ranks": [
                    {
                        "rank": i,
                        "elapsed_ms": r[0],
                        "first_error_step": r[1],
                        "max_growth_kib": r[2],
                        "peak_allocated_kib": r[3],
                        "reserved_kib": r[4],
                    }
                    for i, r in enumerate(rows)
                ],
            }


def validate_resources(perf, execution, size):
    for field in RESOURCE_FIELDS:
        values = perf.get(field)
        if not isinstance(values, list) or len(values) != size:
            raise ValueError(f"incomplete MoE {field}")
        for value in values:
            nonnegative_integer(
                value, field, positive=field != "capture_us" or execution != "eager"
            )
    if execution == "eager" and any(perf["capture_us"]):
        raise ValueError("unexpected eager capture")
    if any(
        a > r
        for a, r in zip(
            perf["peak_allocated_kib"], perf["peak_reserved_kib"], strict=True
        )
    ):
        raise ValueError("inconsistent MoE memory peaks")


def validate_measurements(plan, result, opts):
    """Recompute summaries from raw workers and check all requested soak windows."""
    validate_workload({**plan, "mode": "hccl"}, opts)
    size = len(plan["send"])
    perf = result.get("performance", {})
    count = opts.get("windows", 1)
    samples = perf.get("rank_us", [])
    if (
        result.get("moe") != opts
        or len(samples) != size
        or any(
            len(row) != count * opts["steps"] or any(type(v) is not int for v in row)
            for row in samples
        )
    ):
        raise ValueError("incomplete MoE timing samples")
    # Legacy eager reports predate the optional execution field.
    if count > 1 or "execution" in opts or "execution" in perf:
        execution = opts.get("execution", "eager")
        if perf.get("execution") != execution:
            raise ValueError("mismatched MoE execution mode")
        validate_resources(perf, execution, size)
    if count > 1:
        windows = perf.get("window_resources")
        if not isinstance(windows, list) or len(windows) != count:
            raise ValueError("incomplete window resources")
        for window in windows:
            exact_fields(window, set(RESOURCE_FIELDS), "window resources")
            validate_resources(window, execution, size)
        if any(perf[key] != value for key, value in resource_maxima(windows).items()):
            raise ValueError("inconsistent window resource maxima")
    expected = summarize_times(samples, sum(map(sum, plan["send"])) // 2)
    if (
        any(perf.get(key) != value for key, value in expected.items())
        or perf.get("dtype") != "float32"
        or perf.get("cross_node_bytes_per_step")
        != 2 * plan["cross_node_rows"] * plan["hidden"] * 4
    ):
        raise ValueError("inconsistent MoE performance summary")
    steps = expected["step_ms"]
    summary = {
        "performance": {
            "steps": len(steps),
            "p50_ms": expected["p50_ms"],
            "p99_ms": expected["p99_ms"],
            "p999_ms": linear_percentile(steps, 0.999),
            "max_ms": expected["max_ms"],
            "slowest_step": steps.index(expected["max_ms"]),
            "tokens_per_second": expected["tokens_per_second"],
        }
    }
    if not opts["soak_seconds"]:
        return summary
    soak = result.get("soak", {})
    ranks = soak.get("ranks", [])
    if (
        len(ranks) != size
        or soak.get("reason") != ""
        or type(soak.get("steps")) is not int
        or soak["steps"] <= 0
        or soak["steps"] % 100 != 0
        or type(soak.get("elapsed_ms")) is not int
        or any(type(row.get("elapsed_ms")) is not int for row in ranks)
        or soak["elapsed_ms"] != min(row["elapsed_ms"] for row in ranks)
        or soak["elapsed_ms"] < opts["soak_seconds"] * 1000
        or any(
            row["rank"] != i
            or type(row.get("first_error_step")) is not int
            or type(row.get("max_growth_kib")) is not int
            or row["first_error_step"] != 0
            or not 0 <= row["max_growth_kib"] * 1024 <= opts["max_growth_bytes"]
            for i, row in enumerate(ranks)
        )
    ):
        raise ValueError("incomplete or failed MoE soak")
    return {**summary, "soak_ms": soak["elapsed_ms"]}
