# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# docs/skill-catalog.md file.

"""Merge projected annotations and label consecutive kernels on each display lane."""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import groupby
from typing import Any

from .lane_packing import SLICE_CATEGORIES


def _annotation_signature(event: dict[str, Any]) -> str:
    """Identify annotations that differ only in their measured interval.

    Args:
        event: GPU annotation event.

    Returns:
        Stable serialized identity excluding only timestamp and duration.
    """

    identity = {key: value for key, value in event.items() if key not in {"ts", "dur"}}
    return json.dumps(identity, sort_keys=True, separators=(",", ":"))


def coalesce_gpu_annotations(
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


def convert_kernel_annotations(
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
        ordered = sorted(lane_events, key=lambda event: (event["ts"], event["dur"]))
        # Unlabelled kernels separate runs even if the next label is the same.
        for name, group in groupby(ordered, key=_kernel_annotation_name):
            if name is None:
                continue
            block = list(group)
            converted += len(block)
            last = block[-1]
            annotations.append(
                _kernel_annotation_event(
                    name,
                    pid,
                    annotation_tids[(pid, tid)],
                    float(block[0]["ts"]),
                    float(last["ts"]) + float(last["dur"]),
                )
            )
    return events + annotations, converted, len(annotations)
