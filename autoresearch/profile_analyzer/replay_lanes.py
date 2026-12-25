# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# docs/skill-catalog.md file.

"""Pack CUDA Graph replay slices into display lanes without changing timings."""

from __future__ import annotations

import bisect
import json
import math
from collections import Counter, defaultdict
from typing import Any

from .lane_packing import (
    SLICE_CATEGORIES,
    Assignment,
    annotation_lane_tids,
    assign_lanes,
    lane_metadata,
)
from .lane_packing import (
    Slice as Slice,
)
from .pipeline_flows import add_single_rank_pp_flows
from .replay_annotations import coalesce_gpu_annotations, convert_kernel_annotations
from .trace_io import reject_display_copy, require_trace_events

METADATA_NAMES = {"thread_name", "thread_sort_index"}


def _nearest_lane(
    assignment_starts: dict[tuple[int, int], list[float]],
    assignment_values: dict[tuple[int, int], list[Assignment]],
    pid: int,
    tid: int,
    timestamp: float,
) -> int | None:
    """Find the lane of the nearest slice on an original GPU stream.

    Args:
        assignment_starts: Sorted slice starts by original process/thread.
        assignment_values: Assignments parallel to ``assignment_starts``.
        pid: Original event process ID.
        tid: Original event thread/stream ID.
        timestamp: Event timestamp.

    Returns:
        Compacted thread ID, or ``None`` when the stream has no slices.
    """

    key = (pid, tid)
    starts = assignment_starts.get(key)
    if not starts:
        return None
    values = assignment_values[key]
    position = bisect.bisect_left(starts, timestamp)
    candidates = range(max(0, position - 1), min(len(values), position + 2))
    best = min(
        candidates,
        key=lambda index: (
            0
            if values[index].start <= timestamp <= values[index].end
            else min(
                abs(timestamp - values[index].start),
                abs(timestamp - values[index].end),
            )
        ),
    )
    return values[best].new_tid


def _slice_signature(event: dict[str, Any]) -> tuple[Any, ...]:
    """Return fields that must remain identical after compaction.

    Args:
        event: Measured GPU slice.

    Returns:
        Slice identity excluding only display placement.
    """

    args = dict(event.get("args", {}))
    args.pop("stream", None)
    return (
        event.get("name"),
        event.get("cat"),
        event.get("ph"),
        event.get("pid"),
        event.get("ts"),
        event.get("dur"),
        json.dumps(args, sort_keys=True, separators=(",", ":")),
    )


def _validate_compaction(
    original_events: list[dict[str, Any]],
    compacted_events: list[dict[str, Any]],
    assignments: list[Assignment],
) -> dict[str, Any]:
    """Verify slice identity and non-overlap of every compacted lane.

    Args:
        original_events: Unmodified trace events.
        compacted_events: Post-processed trace events.
        assignments: Expected lane assignments.

    Returns:
        Machine-readable verification summary.

    Raises:
        ValueError: If measured slices changed or compacted lanes overlap.
    """

    original_slices = [
        event for event in original_events if event.get("cat") in SLICE_CATEGORIES
    ]
    compacted_slices = [
        event for event in compacted_events if event.get("cat") in SLICE_CATEGORIES
    ]
    if not len(original_slices) == len(compacted_slices) == len(assignments):
        raise ValueError("measured GPU slice count changed")
    for index, (original, compacted) in enumerate(
        zip(original_slices, compacted_slices, strict=True)
    ):
        tid = assignments[index].new_tid
        if compacted["tid"] != tid or compacted["args"]["stream"] != tid:
            raise ValueError(f"measured GPU slice {index} assigned to wrong lane")
        if _slice_signature(original) != _slice_signature(compacted):
            raise ValueError(f"measured GPU slice {index} changed")

    intervals: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for item in assignments:
        intervals[(item.pid, item.new_tid)].append((item.start, item.end))
    for lane, values in intervals.items():
        previous_end = float("-inf")
        for start, end in sorted(values):
            if start < previous_end:
                raise ValueError(f"compacted lane {lane} contains overlapping slices")
            previous_end = max(previous_end, end)

    original_streams = {(item.pid, item.old_tid) for item in assignments}
    compacted_lanes = {(item.pid, item.new_tid) for item in assignments}
    groups = Counter(item.group for item in assignments)
    group_lanes = Counter((item.pid, item.group, item.new_tid) for item in assignments)
    return {
        "measured_slices": len(assignments),
        "original_streams": len(original_streams),
        "compacted_lanes": len(compacted_lanes),
        "slice_groups": dict(sorted(groups.items())),
        "lanes_by_group": dict(
            sorted(Counter(group for _, group, _ in group_lanes).items())
        ),
    }


def copy_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy events and their mutable argument dictionaries.

    Args:
        events: Original trace events.

    Returns:
        Events safe to mutate without changing the input trace.
    """

    copied = [dict(event) for event in events]
    for event in copied:
        if isinstance(event.get("args"), dict):
            event["args"] = dict(event["args"])
    return copied


def _index_assignments(
    assignments: list[Assignment],
) -> tuple[
    dict[tuple[int, int], list[float]],
    dict[tuple[int, int], list[Assignment]],
    dict[tuple[int, int, float], int],
    dict[tuple[int, int, float], int],
]:
    """Index assignments for point and nearest-slice lookup.

    Args:
        assignments: Compacted slice assignments.

    Returns:
        Sorted starts, assignments by old stream, and start and end mappings.
    """

    by_old_stream: dict[tuple[int, int], list[Assignment]] = defaultdict(list)
    start_points = {}
    for item in assignments:
        by_old_stream[(item.pid, item.old_tid)].append(item)
        start_points[(item.pid, item.old_tid, item.start)] = item.new_tid
    for values in by_old_stream.values():
        values.sort(key=lambda item: item.start)
    starts = {
        key: [item.start for item in values] for key, values in by_old_stream.items()
    }
    end_points = {
        (item.pid, item.old_tid, item.end): item.new_tid
        for values in by_old_stream.values()
        for item in values
    }
    return starts, by_old_stream, start_points, end_points


def _remap_related_events(
    events: list[dict[str, Any]],
    assignments: list[Assignment],
    annotation_tids: dict[tuple[int, int], int],
) -> tuple[list[dict[str, Any]], int, int]:
    """Remove old metadata and attach flows and projected annotations to display lanes."""
    assignment_starts, by_old_stream, start_points, end_points = _index_assignments(
        assignments
    )
    old_streams = set(by_old_stream)
    flow_events = flow_events_mapped = annotation_events_mapped = 0
    retained = []
    for event in events:
        pid = event.get("pid")
        tid = event.get("tid")
        if not isinstance(pid, int) or not isinstance(tid, int):
            retained.append(event)
            continue
        original_key = (pid, tid)
        is_old_metadata = (
            event.get("ph") == "M"
            and event.get("name") in METADATA_NAMES
            and original_key in old_streams
        )
        if is_old_metadata:
            continue
        if event.get("cat") == "ac2g" and original_key in old_streams:
            flow_events += 1
            timestamp = float(event.get("ts", 0))
            if event.get("ph") == "s":
                mapped = None
                # GPU dependency arrows start at slice ends. Float conversion can
                # round ts + dur one representable value away from the end stamp.
                for point in (
                    timestamp,
                    math.nextafter(timestamp, -math.inf),
                    math.nextafter(timestamp, math.inf),
                ):
                    mapped = end_points.get((pid, tid, point))
                    if mapped is not None:
                        break
            else:
                mapped = start_points.get((pid, tid, timestamp))
            if mapped is not None:
                event["tid"] = mapped
                flow_events_mapped += 1
        elif event.get("cat") == "gpu_user_annotation" and original_key in old_streams:
            mapped = _nearest_lane(
                assignment_starts,
                by_old_stream,
                pid,
                tid,
                float(event.get("ts", 0)),
            )
            if mapped is not None:
                event["tid"] = annotation_tids[(pid, mapped)]
                annotation_events_mapped += 1
        retained.append(event)
    if flow_events_mapped != flow_events:
        raise ValueError(
            f"mapped {flow_events_mapped}/{flow_events} GPU ac2g flow endpoints"
        )
    return retained, flow_events_mapped, annotation_events_mapped


def compact_trace(
    trace: dict[str, Any],
    *,
    include_local_pp_flows: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compact CUDA graph streams in a parsed PyTorch profiler trace.

    Args:
        trace: Parsed profiler trace.
        include_local_pp_flows: Add same-rank PP dependency arrows.

    Returns:
        Pair of compacted trace and verification summary.

    Raises:
        ValueError: If the trace schema or compaction invariants are invalid.
    """

    reject_display_copy(trace)
    original_events = require_trace_events(trace)
    events = copy_events(original_events)
    assignments = assign_lanes(original_events)
    annotation_tids = annotation_lane_tids(assignments)
    for item in assignments:
        events[item.event_index]["tid"] = item.new_tid
        events[item.event_index]["args"]["stream"] = item.new_tid
    retained, flow_events_mapped, annotation_events_mapped = _remap_related_events(
        events,
        assignments,
        annotation_tids,
    )
    retained, annotation_events_coalesced = coalesce_gpu_annotations(retained)
    (
        retained,
        kernel_annotations_converted,
        kernel_annotation_blocks,
    ) = convert_kernel_annotations(retained, annotation_tids)
    retained.extend(lane_metadata(assignments, annotation_tids, retained))
    compacted = dict(trace)
    compacted["traceEvents"] = retained
    compacted["cuda_graph_stream_compaction"] = {
        "algorithm": "semantic interval partitioning",
        "measurement_policy": (
            "visualization only; measured GPU slices unchanged; overlapping "
            "identical GPU annotations coalesced; per-kernel CUDA graph "
            "annotations converted to lane-local spans"
        ),
        "source": "autoresearch/profile_analyzer/compact.py",
    }
    summary = _validate_compaction(original_events, retained, assignments)
    summary["gpu_flow_endpoints_mapped"] = flow_events_mapped
    summary["gpu_annotations_mapped"] = annotation_events_mapped
    summary["gpu_annotations_coalesced"] = annotation_events_coalesced
    summary["kernel_annotations_converted"] = kernel_annotations_converted
    summary["kernel_annotation_blocks"] = kernel_annotation_blocks
    summary["gpu_annotations_retained"] = sum(
        event.get("cat") == "gpu_user_annotation" for event in retained
    )
    summary["cuda_graph_launches"] = sum(
        event.get("name") == "cudaGraphLaunch" for event in retained
    )
    if include_local_pp_flows:
        add_single_rank_pp_flows(compacted, summary)
    return compacted, summary
