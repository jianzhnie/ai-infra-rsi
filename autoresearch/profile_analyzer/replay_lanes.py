# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# docs/skill-catalog.md file.

"""Pack CUDA Graph replay slices into display lanes without changing timings."""

from __future__ import annotations

import bisect
import heapq
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .pipeline_flows import add_single_rank_pp_flows
from .trace_io import require_trace_events

SLICE_CATEGORIES = {"kernel", "Kernel", "gpu_memcpy", "gpu_memset"}
METADATA_NAMES = {"thread_name", "thread_sort_index"}
GROUP_ORDER = (
    "compute",
    "symmetric_memory_barrier",
    "nccl_all_gather",
    "nccl_reduce_scatter",
    "nccl_all_reduce",
    "nccl_other",
    "memcpy",
    "memset",
)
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
class Assignment:
    """A slice assignment to a compacted visualization lane."""

    event_index: int
    pid: int
    old_tid: int
    start: float
    end: float
    group: str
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
            or args.get("stream") is None
        ):
            raise ValueError(f"GPU slice {index} lacks pid/tid/ts/dur/stream")
        if event["tid"] != args["stream"]:
            raise ValueError(
                f"GPU slice {index} has tid {event['tid']} != stream {args['stream']}"
            )
        start = float(event["ts"])
        duration = float(event["dur"])
        if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
            raise ValueError(f"GPU slice {index} has invalid timestamp or duration")
        slices.append(
            Slice(
                event_index=index,
                pid=int(event["pid"]),
                old_tid=int(event["tid"]),
                start=start,
                end=start + duration,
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


def _assign_lanes(
    events: list[dict[str, Any]], slices: list[Slice]
) -> list[Assignment]:
    """Create compact lane assignments for all measured slices.

    Args:
        events: Original trace events, used to avoid existing thread IDs.
        slices: Extracted measured GPU slices.

    Returns:
        One assignment per measured slice.
    """

    integer_tids = [
        event["tid"] for event in events if isinstance(event.get("tid"), int)
    ]
    next_tid = max(integer_tids, default=0) + 1000
    by_process_group: dict[tuple[int, str], list[Slice]] = defaultdict(list)
    for item in slices:
        by_process_group[(item.pid, item.group)].append(item)

    assignments = []
    for pid in sorted({item.pid for item in slices}):
        present_groups = {item.group for item in slices if item.pid == pid}
        ordered_groups = [group for group in GROUP_ORDER if group in present_groups]
        ordered_groups.extend(sorted(present_groups.difference(GROUP_ORDER)))
        for group in ordered_groups:
            group_slices = by_process_group[(pid, group)]
            packed = _pack_group(group_slices)
            lane_count = max(packed.values(), default=-1) + 1
            tids = [next_tid + lane for lane in range(lane_count)]
            next_tid += lane_count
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
                        new_tid=tids[lane],
                    )
                )
    return sorted(assignments, key=lambda value: value.event_index)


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


def _annotation_lane_tids(
    events: list[dict[str, Any]], assignments: list[Assignment]
) -> dict[tuple[int, int], int]:
    """Allocate a dedicated annotation track above every compacted lane."""

    integer_tids = [
        event["tid"] for event in events if isinstance(event.get("tid"), int)
    ]
    integer_tids.extend(item.new_tid for item in assignments)
    next_tid = max(integer_tids, default=0) + 1000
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


def _lane_metadata(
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
    metadata = []
    sort_index = 0
    for pid, tid, group, lane in lanes:
        lane_suffix = (
            f" {lane + 1}"
            if sum(
                other.pid == pid and other.group == group and other.lane != lane
                for other in assignments
            )
            else ""
        )
        label = GROUP_LABELS.get(group, group.replace("_", " ").title()) + lane_suffix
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


def _slice_signature(event: dict[str, Any]) -> tuple[Any, ...]:
    """Return fields that must remain identical after compaction.

    Args:
        event: Measured GPU slice.

    Returns:
        Immutable signature excluding display placement and the converted
        per-kernel annotation.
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
    if len(original_slices) != len(compacted_slices):
        raise ValueError("measured GPU slice count changed")
    for index, (original, compacted) in enumerate(
        zip(original_slices, compacted_slices, strict=True)
    ):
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


def _annotation_signature(event: dict[str, Any]) -> str:
    """Identify annotations that differ only in their measured interval.

    Args:
        event: GPU annotation event.

    Returns:
        Stable serialized identity excluding only timestamp and duration.
    """

    identity = {key: value for key, value in event.items() if key not in {"ts", "dur"}}
    return json.dumps(identity, sort_keys=True, separators=(",", ":"))


def _coalesce_gpu_annotations(
    events: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Merge duplicate annotation spans created by compacting replay streams.

    PyTorch emits one projected GPU annotation per original CUDA stream. Once
    those streams share a visualization lane, semantically identical spans can
    overlap heavily. Their union carries the same information without obscuring
    the measured GPU slices underneath.

    Args:
        events: Remapped trace events.

    Returns:
        Events with overlapping identical annotations merged, and the number of
        redundant events removed.
    """

    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, event in enumerate(events):
        if (
            event.get("cat") == "gpu_user_annotation"
            and event.get("ph") == "X"
            and isinstance(event.get("ts"), int | float)
            and isinstance(event.get("dur"), int | float)
            and event["dur"] >= 0
        ):
            grouped[_annotation_signature(event)].append((index, event))

    replacements: dict[int, dict[str, Any]] = {}
    skipped_indices = set()
    removed = 0

    def merge_cluster(cluster: list[tuple[int, dict[str, Any]]]) -> None:
        nonlocal removed
        if len(cluster) == 1:
            return
        replacement_index = min(index for index, _ in cluster)
        start = min(float(event["ts"]) for _, event in cluster)
        end = max(float(event["ts"]) + float(event["dur"]) for _, event in cluster)
        replacement = dict(events[replacement_index])
        replacement["ts"] = start
        replacement["dur"] = end - start
        replacements[replacement_index] = replacement
        skipped_indices.update(
            index for index, _ in cluster if index != replacement_index
        )
        removed += len(cluster) - 1

    for values in grouped.values():
        ordered = sorted(
            values,
            key=lambda value: (
                float(value[1]["ts"]),
                float(value[1]["ts"]) + float(value[1]["dur"]),
                value[0],
            ),
        )
        cluster = [ordered[0]]
        cluster_end = float(ordered[0][1]["ts"]) + float(ordered[0][1]["dur"])
        for value in ordered[1:]:
            event = value[1]
            start = float(event["ts"])
            end = start + float(event["dur"])
            if start <= cluster_end:
                cluster.append(value)
                cluster_end = max(cluster_end, end)
            else:
                merge_cluster(cluster)
                cluster = [value]
                cluster_end = end
        merge_cluster(cluster)

    retained = [
        replacements.get(index, event)
        for index, event in enumerate(events)
        if index not in skipped_indices
    ]
    return retained, removed


def _kernel_annotation_name(event: dict[str, Any]) -> str | None:
    """Return a per-kernel CUDA graph annotation."""

    args = event.get("args")
    if not isinstance(args, dict):
        return None
    name = args.get("name")
    if not isinstance(name, str) or not name:
        return None
    return name


def _kernel_annotation_event(
    name: str,
    pid: int,
    tid: int,
    start: float,
    end: float,
) -> dict[str, Any]:
    """Create a GPU annotation spanning neighboring annotated kernels."""

    return {
        "name": name,
        "cat": "gpu_user_annotation",
        "ph": "X",
        "pid": pid,
        "tid": tid,
        "ts": start,
        "dur": end - start,
        "args": {},
    }


def _convert_kernel_annotations(
    events: list[dict[str, Any]],
    annotation_tids: dict[tuple[int, int], int],
) -> tuple[list[dict[str, Any]], int, int]:
    """Replace per-kernel labels with lane-local annotation spans."""

    by_lane: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        if event.get("cat") in SLICE_CATEGORIES:
            by_lane[(int(event["pid"]), int(event["tid"]))].append(event)

    annotations = []
    converted = 0
    for (pid, tid), lane_events in sorted(by_lane.items()):
        current_name = None
        current_start = current_end = 0.0
        ordered = sorted(lane_events, key=lambda event: (event["ts"], event["dur"]))
        for event in ordered:
            name = _kernel_annotation_name(event)
            start = float(event["ts"])
            end = start + float(event["dur"])
            if name != current_name:
                if current_name is not None:
                    annotations.append(
                        _kernel_annotation_event(
                            current_name,
                            pid,
                            annotation_tids[(pid, tid)],
                            current_start,
                            current_end,
                        )
                    )
                current_name = name
                current_start = start
            if name is not None:
                converted += 1
                current_end = end
        if current_name is not None:
            annotations.append(
                _kernel_annotation_event(
                    current_name,
                    pid,
                    annotation_tids[(pid, tid)],
                    current_start,
                    current_end,
                )
            )
    return events + annotations, converted, len(annotations)


def _remap_related_events(
    events: list[dict[str, Any]],
    assignment_starts: dict[tuple[int, int], list[float]],
    by_old_stream: dict[tuple[int, int], list[Assignment]],
    start_points: dict[tuple[int, int, float], int],
    end_points: dict[tuple[int, int, float], int],
    annotation_tids: dict[tuple[int, int], int],
) -> tuple[list[dict[str, Any]], int, int]:
    """Remap GPU flows and annotations, and replace old stream metadata.

    Args:
        events: Events whose measured slices have already been remapped.
        assignment_starts: Sorted slice starts by old process and stream.
        by_old_stream: Assignments by old process and stream.
        start_points: New lanes keyed by old process, stream, and slice start.
        end_points: New lanes keyed by old process, stream, and slice end.
        annotation_tids: Dedicated annotation track for each compacted lane.

    Returns:
        Retained events, mapped flow count, and mapped annotation count.

    Raises:
        ValueError: If a GPU flow endpoint cannot be matched to a slice.
    """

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

    original_events = require_trace_events(trace)
    events = copy_events(original_events)
    slices = _extract_slices(original_events)
    assignments = _assign_lanes(original_events, slices)
    assignment_starts, by_old_stream, start_points, end_points = _index_assignments(
        assignments
    )
    annotation_tids = _annotation_lane_tids(original_events, assignments)
    for item in assignments:
        events[item.event_index]["tid"] = item.new_tid
        events[item.event_index]["args"]["stream"] = item.new_tid
    retained, flow_events_mapped, annotation_events_mapped = _remap_related_events(
        events,
        assignment_starts,
        by_old_stream,
        start_points,
        end_points,
        annotation_tids,
    )
    retained, annotation_events_coalesced = _coalesce_gpu_annotations(retained)
    (
        retained,
        kernel_annotations_converted,
        kernel_annotation_blocks,
    ) = _convert_kernel_annotations(retained, annotation_tids)
    retained.extend(_lane_metadata(assignments, annotation_tids, retained))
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
