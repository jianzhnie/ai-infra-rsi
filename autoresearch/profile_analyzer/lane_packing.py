# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# docs/skill-catalog.md file.

"""Assign measured slices to non-overlapping display tracks and name the lanes."""

from __future__ import annotations

import heapq
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

SLICE_CATEGORIES = {"kernel", "Kernel", "gpu_memcpy", "gpu_memset"}
# Insertion order is the display order for semantic groups.
GROUP_LABELS = {
    "compute": "Compute",
    "symmetric_memory_barrier": "Symmetric-memory barrier",
    "nccl_all_gather": "NCCL all-gather",
    "nccl_reduce_scatter": "NCCL reduce-scatter",
    "nccl_all_reduce": "NCCL all-reduce",
    "nccl_other": "NCCL other",
    "memcpy": "GPU memcpy",
    "memset": "GPU memset",
}


@dataclass(frozen=True)
class Slice:
    """A measured GPU slice and its position in ``traceEvents``."""

    event_index: int
    pid: int
    old_tid: int
    start: float
    end: float
    group: str


@dataclass(frozen=True)
class Assignment(Slice):
    """A slice assignment to a compacted visualization lane."""

    lane: int
    new_tid: int


def _classify_slice(event: dict[str, Any]) -> str:
    """Classify a measured GPU slice into a display group.

    Args:
        event: Chrome-trace event.

    Returns:
        Stable display-group identifier.
    """

    category = event.get("cat")
    name = event.get("name", "").lower()
    if category == "gpu_memcpy":
        return "memcpy"
    if category == "gpu_memset":
        return "memset"
    if "nccl" in name:
        if "allgather" in name:
            return "nccl_all_gather"
        if "reducescatter" in name:
            return "nccl_reduce_scatter"
        if "allreduce" in name:
            return "nccl_all_reduce"
        return "nccl_other"
    if "symmetric_memory" in name and "barrier" in name:
        return "symmetric_memory_barrier"
    return "compute"


def _extract_slices(events: list[dict[str, Any]]) -> list[Slice]:
    """Extract measured GPU slices that have a profiler stream.

    Args:
        events: Trace event list.

    Returns:
        Measured slices in trace-event order.

    Raises:
        ValueError: If a measured slice lacks required scheduling metadata.
    """

    slices = []
    for index, event in enumerate(events):
        if event.get("cat") not in SLICE_CATEGORIES:
            continue
        args = event.get("args", {})
        required = ("pid", "tid", "ts", "dur")
        if (
            any(event.get(field) is None for field in required)
            or not isinstance(args, dict)
            or args.get("stream") is None
        ):
            raise ValueError(f"GPU slice {index} lacks pid/tid/ts/dur/stream")
        if event["tid"] != args["stream"]:
            raise ValueError(
                f"GPU slice {index} has tid {event['tid']} != stream {args['stream']}"
            )
        try:
            pid, tid = int(event["pid"]), int(event["tid"])
            start, duration = float(event["ts"]), float(event["dur"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"GPU slice {index} has invalid pid/tid/ts/dur") from exc
        end = start + duration
        if not math.isfinite(start) or not math.isfinite(end) or duration < 0:
            raise ValueError(f"GPU slice {index} has invalid timestamp or duration")
        slices.append(
            Slice(
                event_index=index,
                pid=pid,
                old_tid=tid,
                start=start,
                end=end,
                group=_classify_slice(event),
            )
        )
    if not slices:
        raise ValueError("trace contains no GPU kernel/memcpy/memset slices")
    return slices


def _pack_group(slices: Iterable[Slice]) -> dict[int, int]:
    """Assign non-overlapping display lanes with interval partitioning.

    Args:
        slices: Slices from one GPU process and semantic group.

    Returns:
        Mapping from trace-event index to zero-based lane number.
    """

    active: list[tuple[float, int]] = []
    free_lanes: list[int] = []
    assignments = {}
    lane_count = 0
    for item in sorted(slices, key=lambda value: (value.start, value.end)):
        while active and active[0][0] <= item.start:
            _, lane = heapq.heappop(active)
            heapq.heappush(free_lanes, lane)
        if free_lanes:
            lane = heapq.heappop(free_lanes)
        else:
            lane = lane_count
            lane_count += 1
        assignments[item.event_index] = lane
        heapq.heappush(active, (item.end, lane))
    return assignments


def assign_lanes(events: list[dict[str, Any]]) -> list[Assignment]:
    """Pack each process and semantic group separately, above existing thread IDs."""
    slices = _extract_slices(events)
    next_tid = (
        max((e["tid"] for e in events if isinstance(e.get("tid"), int)), default=0)
        + 1000
    )
    by_process: dict[int, dict[str, list[Slice]]] = {}
    for item in slices:
        by_process.setdefault(item.pid, {}).setdefault(item.group, []).append(item)

    assignments = []
    for pid, groups in sorted(by_process.items()):
        for group in GROUP_LABELS:
            if group not in groups:
                continue
            group_slices = groups[group]
            packed = _pack_group(group_slices)
            lane_count = max(packed.values(), default=-1) + 1
            for item in group_slices:
                lane = packed[item.event_index]
                assignments.append(
                    Assignment(
                        event_index=item.event_index,
                        pid=pid,
                        old_tid=item.old_tid,
                        start=item.start,
                        end=item.end,
                        group=group,
                        lane=lane,
                        new_tid=next_tid + lane,
                    )
                )
            next_tid += lane_count
    return sorted(assignments, key=lambda value: value.event_index)


def annotation_lane_tids(assignments: list[Assignment]) -> dict[tuple[int, int], int]:
    """All assigned IDs already exceed the maximum original thread ID."""
    next_tid = max(item.new_tid for item in assignments) + 1000
    lanes = sorted({(item.pid, item.new_tid) for item in assignments})
    return {lane: next_tid + index for index, lane in enumerate(lanes)}


def _thread_metadata(
    pid: int, tid: int, name: str, sort_index: int
) -> list[dict[str, Any]]:
    """Build Perfetto name and ordering metadata for one thread."""

    return [
        {
            "name": "thread_name",
            "ph": "M",
            "pid": pid,
            "tid": tid,
            "args": {"name": name},
        },
        {
            "name": "thread_sort_index",
            "ph": "M",
            "pid": pid,
            "tid": tid,
            "args": {"sort_index": sort_index},
        },
    ]


def lane_metadata(
    assignments: list[Assignment],
    annotation_tids: dict[tuple[int, int], int],
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build Perfetto thread metadata for compacted lanes.

    Args:
        assignments: Compacted slice assignments.
        annotation_tids: Dedicated annotation track for each compacted lane.
        events: Remapped events used to identify populated annotation tracks.

    Returns:
        ``thread_name`` and ``thread_sort_index`` metadata events.
    """

    lanes = sorted(
        {(item.pid, item.new_tid, item.group, item.lane) for item in assignments},
        key=lambda value: (value[0], value[1]),
    )
    used_annotation_tids = {
        (event["pid"], event["tid"])
        for event in events
        if event.get("cat") == "gpu_user_annotation"
    }
    lane_counts = Counter((pid, group) for pid, _, group, _ in lanes)
    metadata = []
    sort_index = 0
    for pid, tid, group, lane in lanes:
        lane_suffix = f" {lane + 1}" if lane_counts[pid, group] > 1 else ""
        label = GROUP_LABELS[group] + lane_suffix
        annotation_tid = annotation_tids[(pid, tid)]
        if (pid, annotation_tid) in used_annotation_tids:
            metadata.extend(
                _thread_metadata(
                    pid,
                    annotation_tid,
                    f"{label} annotations",
                    sort_index,
                )
            )
            sort_index += 1
        metadata.extend(_thread_metadata(pid, tid, label, sort_index))
        sort_index += 1
    return metadata
