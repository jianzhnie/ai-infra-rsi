"""Interpret torch_npu Level1 MoE windows without importing the device workload."""

from bisect import bisect_right
from decimal import Decimal, InvalidOperation

from autoresearch.common.validation import (
    finite_number,
    finite_value,
    required_mapping,
    required_text,
)


def _step_windows(events, steps):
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
        required_mapping(event, "trace event")
        if required_text(event.get("ph"), "event phase") != "X":
            continue
        name = required_text(event.get("name"), "event name")
        if not name.startswith(prefixes):
            continue
        if name.startswith("end_sync") and name != "end_sync":
            raise ValueError("unexpected end_sync marker")
        # torch_npu exports fractional epoch microseconds as decimal strings.
        try:
            start = Decimal(str(event.get("ts")))
        except InvalidOperation as exc:
            raise ValueError("invalid trace timestamp") from exc
        if not start.is_finite():
            raise ValueError("invalid trace timestamp")
        finite_value(float(start), "trace timestamp")
        duration = Decimal(str(finite_number(event.get("dur"), "duration")))
        end = start + duration
        if end <= start:
            raise ValueError("unrepresentable trace interval")
        selected.append((start, end, name))
    windows = []
    barriers = []
    runtime = []
    # A step marker owns events at its start, even when they end before it.
    selected.sort(
        key=lambda item: (
            item[0],
            not item[2].startswith("moe_step_"),
            item[1],
            item[2],
        )
    )
    for start, end, name in selected:
        if name.startswith("AscendCL@aclrtSynchronize"):
            runtime.append((start, end))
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

    # An API can straddle a marker. Assign it to every intersected window,
    # then clip against the actual end_sync interval during accounting.
    ends = [window[1] for window in windows]
    for start, end in runtime:
        index = bisect_right(ends, start)
        while index < len(windows) and windows[index][0] < end:
            windows[index][2].setdefault("runtime", []).append((start, end))
            index += 1
    return windows, barriers


def trace_steps(events, steps):
    """Compute local phase durations without comparing clocks across ranks."""
    windows, barriers = _step_windows(events, steps)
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
        adds = ops["aclnnAdd_"]
        if (
            not b <= mm_start <= mm_end <= c
            or d > add_start
            or sync_end < add_end
            or (len(adds) == 2 and adds[0][1] > a)
        ):
            raise ValueError(f"inconsistent device order in step {index}")
        runtime = [
            (max(x, sync_start), min(y, sync_end))
            for x, y in ops.get("runtime", [])
            if x < sync_end and y > sync_start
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
                "pre_dispatch_us": float(a - barrier_end),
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
