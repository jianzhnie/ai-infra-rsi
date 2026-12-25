# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# docs/skill-catalog.md file.

"""Reconstruct local and cross-rank pipeline dependencies for display."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from autoresearch.common.validation import nonnegative_integer, required_mapping

PP_ANNOTATION_PATTERN = re.compile(
    r"^PP:(?P<stage>\d+)(?P<operation>SEND_F|RECV_F|SEND_B|RECV_B|F|B)"
    r"(?P<microbatch>\d+)$"
)
PP_UNSHARD_ANNOTATION_PATTERN = re.compile(r"^PP:(?P<stage>\d+)UNSHARD$")


@dataclass(frozen=True)
class PPAnnotationBlock:
    """One PP operation span on a GPU annotation track."""

    stage: int
    operation: str
    microbatch: int | None
    pid: int
    tid: int
    start: float
    end: float

    @property
    def label(self) -> str:
        """Return the concise PP operation label shown on flow arrows."""

        microbatch = "" if self.microbatch is None else self.microbatch
        return f"{self.stage}{self.operation}{microbatch}"


def global_rank_for_trace(trace: dict[str, Any]) -> int:
    """Read the distributed rank recorded in a Kineto trace."""

    distributed_info = trace.get("distributedInfo")
    if not isinstance(distributed_info, dict):
        raise ValueError("trace is missing distributedInfo")
    return nonnegative_integer(distributed_info.get("rank"), "distributedInfo.rank")


def pp_rank_mapping(traces: list[dict[str, Any]]) -> dict[int, int]:
    """Require the recorded PP groups to agree before drawing cross-rank flows."""
    global_ranks = {global_rank_for_trace(trace) for trace in traces}
    if len(global_ranks) != len(traces):
        raise ValueError("PP traces contain duplicate distributed ranks")
    worlds = set()
    groups = set()
    for trace in traces:
        info = trace["distributedInfo"]
        if "world_size" in info:
            worlds.add(
                nonnegative_integer(info["world_size"], "world_size", positive=True)
            )
        configs = info.get("pg_config", [])
        if not isinstance(configs, list):
            raise ValueError("Expected a list of process groups")
        for group in configs:
            required_mapping(group, "process group")
            if (
                group.get("pg_name") != "torchtitan_real_pp"
                and group.get("pg_desc") != "mesh_pp"
            ):
                continue
            ranks = group.get("ranks")
            if not isinstance(ranks, list) or not ranks:
                raise ValueError("Expected PP group ranks")
            for rank in ranks:
                nonnegative_integer(rank, "PP group rank")
            if len(set(ranks)) != len(ranks):
                raise ValueError("Duplicate rank within a PP group")
            groups.add(tuple(ranks))
    if worlds:
        world = min(worlds)
        if (
            len(worlds) != 1
            or any(rank >= world for rank in global_ranks)
            or any(max(group) >= world for group in groups)
        ):
            raise ValueError("PP ranks disagree with world_size")
    # Global rank order is a fallback only when there are no PP declarations.
    if not groups:
        return {rank: index for index, rank in enumerate(sorted(global_ranks))}
    matches = [group for group in groups if global_ranks.intersection(group)]
    if len(matches) != 1 or not global_ranks.issubset(matches[0]):
        raise ValueError("Conflicting or incomplete PP groups for selected ranks")
    return {
        rank: index for index, rank in enumerate(matches[0]) if rank in global_ranks
    }


def _pp_annotation_key(event: dict[str, Any]) -> tuple[int, str, int] | None:
    """Parse a PP GPU annotation's stage, operation, and microbatch."""

    if event.get("cat") != "gpu_user_annotation" or event.get("ph") != "X":
        return None
    name = event.get("name")
    match = PP_ANNOTATION_PATTERN.fullmatch(name) if isinstance(name, str) else None
    required = (event.get("pid"), event.get("tid"), event.get("ts"), event.get("dur"))
    if match is None or not all(isinstance(value, int | float) for value in required):
        return None
    return (
        int(match.group("stage")),
        match.group("operation"),
        int(match.group("microbatch")),
    )


def _named_annotation_lanes(
    events: list[dict[str, Any]],
    lane_names: set[str],
) -> set[tuple[int, int]]:
    """Return annotation tracks with one of the requested display names."""

    lanes = set()
    for event in events:
        if event.get("ph") != "M" or event.get("name") != "thread_name":
            continue
        pid = event.get("pid")
        tid = event.get("tid")
        name = event.get("args", {}).get("name")
        if not (
            isinstance(pid, int) and isinstance(tid, int) and isinstance(name, str)
        ):
            continue
        lane_name = name.rsplit(" | ", maxsplit=1)[-1]
        if lane_name in lane_names:
            lanes.add((pid, tid))
    return lanes


def _main_compute_annotation_lanes(
    events: list[dict[str, Any]],
) -> set[tuple[int, int]]:
    """Return the primary compute annotation track for each GPU process."""

    return _named_annotation_lanes(
        events, {"Compute annotations", "Compute 1 annotations"}
    )


def _unshard_annotation_lanes(
    events: list[dict[str, Any]],
) -> set[tuple[int, int]]:
    """Return the first two all-gather annotation tracks for each process."""

    return _named_annotation_lanes(
        events,
        {
            "NCCL all-gather annotations",
            "NCCL all-gather 1 annotations",
            "NCCL all-gather 2 annotations",
        },
    )


def _annotation_block(
    key: tuple[int, str, int], events: list[dict[str, Any]]
) -> PPAnnotationBlock:
    """Build one PP block from overlapping annotations on one lane."""

    representative = min(events, key=lambda event: (event["ts"], event["tid"]))
    stage, operation, microbatch = key
    return PPAnnotationBlock(
        stage=stage,
        operation=operation,
        microbatch=microbatch,
        pid=int(representative["pid"]),
        tid=int(representative["tid"]),
        start=min(float(event["ts"]) for event in events),
        end=max(float(event["ts"]) + float(event["dur"]) for event in events),
    )


def _compute_annotation_blocks(
    key: tuple[int, str, int],
    events: list[dict[str, Any]],
    main_compute_lanes: set[tuple[int, int]],
) -> list[PPAnnotationBlock]:
    """Group parallel spans and represent them on the primary compute lane."""

    ordered = sorted(events, key=lambda event: (event["ts"], event["dur"]))
    clusters = []
    cluster = [ordered[0]]
    cluster_end = float(ordered[0]["ts"]) + float(ordered[0]["dur"])

    def append_cluster(values: list[dict[str, Any]]) -> None:
        main_compute_values = [
            event
            for event in values
            if (int(event["pid"]), int(event["tid"])) in main_compute_lanes
        ]
        if main_compute_values:
            clusters.append(_annotation_block(key, main_compute_values))

    for event in ordered[1:]:
        start = float(event["ts"])
        end = start + float(event["dur"])
        if start <= cluster_end:
            cluster.append(event)
            cluster_end = max(cluster_end, end)
        else:
            append_cluster(cluster)
            cluster = [event]
            cluster_end = end
    append_cluster(cluster)
    return clusters


def _pp_annotation_blocks(events: list[dict[str, Any]]) -> list[PPAnnotationBlock]:
    """Extract logical PP blocks from lane-local GPU annotations."""

    main_compute_lanes = _main_compute_annotation_lanes(events)
    grouped: dict[tuple[int, int, str, int], list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        key = _pp_annotation_key(event)
        if key is not None:
            grouped[(int(event["pid"]), *key)].append(event)
    blocks = []
    for (_, stage, operation, microbatch), values in sorted(grouped.items()):
        key = (stage, operation, microbatch)
        if operation in {"F", "B"}:
            blocks.extend(_compute_annotation_blocks(key, values, main_compute_lanes))
        else:
            blocks.extend(_annotation_block(key, [event]) for event in values)
    return blocks


def _unshard_annotation_blocks(
    events: list[dict[str, Any]],
) -> list[PPAnnotationBlock]:
    """Extract PP unshard blocks from the first two all-gather lanes."""

    unshard_lanes = _unshard_annotation_lanes(events)
    blocks = []
    for event in events:
        pid = event.get("pid")
        tid = event.get("tid")
        name = event.get("name")
        match = (
            PP_UNSHARD_ANNOTATION_PATTERN.fullmatch(name)
            if isinstance(name, str)
            else None
        )
        required = (pid, tid, event.get("ts"), event.get("dur"))
        if (
            event.get("cat") != "gpu_user_annotation"
            or event.get("ph") != "X"
            or match is None
            or not all(isinstance(value, int | float) for value in required)
            or (int(pid), int(tid)) not in unshard_lanes
        ):
            continue
        start = float(event["ts"])
        blocks.append(
            PPAnnotationBlock(
                stage=int(match.group("stage")),
                operation="UNSHARD",
                microbatch=None,
                pid=int(pid),
                tid=int(tid),
                start=start,
                end=start + float(event["dur"]),
            )
        )
    return sorted(blocks, key=lambda block: (block.pid, block.start, block.stage))


def _pair_nearest_blocks(
    sources: list[PPAnnotationBlock], destinations: list[PPAnnotationBlock]
) -> list[tuple[PPAnnotationBlock, PPAnnotationBlock]]:
    """Pair repeated PP blocks by nearest midpoint."""

    candidates = sorted(
        (
            abs((source.start + source.end) - (destination.start + destination.end)),
            source_index,
            destination_index,
        )
        for source_index, source in enumerate(sources)
        for destination_index, destination in enumerate(destinations)
    )
    used_sources = set()
    used_destinations = set()
    pairs = []
    for _, source_index, destination_index in candidates:
        if source_index in used_sources or destination_index in used_destinations:
            continue
        used_sources.add(source_index)
        used_destinations.add(destination_index)
        pairs.append((sources[source_index], destinations[destination_index]))
    return pairs


def _annotation_flow_pair(
    source: PPAnnotationBlock,
    destination: PPAnnotationBlock,
    pid_to_pp_rank: dict[int, int],
    category: str,
    flow_id: int,
    *,
    strictly_forward: bool = False,
) -> list[dict[str, Any]]:
    """Build a flow whose endpoints bind to PP GPU annotation blocks."""

    destination_timestamp = max(source.start, destination.start)
    if strictly_forward and destination_timestamp == source.start:
        destination_timestamp = math.nextafter(source.start, math.inf)
    if destination_timestamp > destination.end:
        return []
    name = f"{source.label} -> {destination.label}"
    args = {
        "source_pp_rank": pid_to_pp_rank[source.pid],
        "destination_pp_rank": pid_to_pp_rank[destination.pid],
        "source_stage": source.stage,
        "destination_stage": destination.stage,
        "source_operation": source.operation,
        "destination_operation": destination.operation,
        "microbatch": (
            source.microbatch
            if source.microbatch is not None
            else destination.microbatch
        ),
    }
    return [
        {
            "name": name,
            "cat": category,
            "ph": "s",
            "bp": "e",
            "pid": source.pid,
            "tid": source.tid,
            "ts": source.start,
            "id": flow_id,
            "args": args,
        },
        {
            "name": name,
            "cat": category,
            "ph": "f",
            "bp": "e",
            "pid": destination.pid,
            "tid": destination.tid,
            "ts": destination_timestamp,
            "id": flow_id,
            "args": args,
        },
    ]


def _send_recv_flow_events(
    blocks: list[PPAnnotationBlock],
    pid_to_pp_rank: dict[int, int],
    first_flow_id: int,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Connect matching send and receive annotation blocks across PP ranks."""

    grouped: dict[tuple[int, str, int], list[PPAnnotationBlock]] = defaultdict(list)
    for block in blocks:
        grouped[(block.stage, block.operation, block.microbatch)].append(block)
    flows = []
    matched_recv_keys = set()
    unmatched = 0
    next_flow_id = first_flow_id
    for (stage, operation, microbatch), sends in sorted(grouped.items()):
        if operation not in {"SEND_F", "SEND_B"}:
            continue
        peer_stage = stage + 1 if operation == "SEND_F" else stage - 1
        recv_key = (peer_stage, f"RECV_{operation[-1]}", microbatch)
        recvs = grouped.get(recv_key, [])
        matched_recv_keys.add(recv_key)
        pairs = _pair_nearest_blocks(sends, recvs)
        unmatched += len(sends) + len(recvs) - 2 * len(pairs)
        for send, recv in pairs:
            pair_flow = _annotation_flow_pair(
                send,
                recv,
                pid_to_pp_rank,
                "pp_send_recv",
                next_flow_id,
                strictly_forward=True,
            )
            flows.extend(pair_flow)
            unmatched += 2 if not pair_flow else 0
            next_flow_id += 1
    unmatched += sum(
        len(values)
        for key, values in grouped.items()
        if key[1].startswith("RECV_") and key not in matched_recv_keys
    )
    return flows, len(flows) // 2, unmatched, next_flow_id


def _local_dependency_flow_events(
    blocks: list[PPAnnotationBlock],
    pid_to_pp_rank: dict[int, int],
    first_flow_id: int,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Connect receive, compute, and send annotation blocks within each stage."""

    grouped: dict[tuple[int, int, str, int], list[PPAnnotationBlock]] = defaultdict(
        list
    )
    for block in blocks:
        grouped[(block.pid, block.stage, block.operation, block.microbatch)].append(
            block
        )
    flows = []
    unmatched = 0
    next_flow_id = first_flow_id
    for (pid, stage, operation, microbatch), computes in sorted(grouped.items()):
        if operation not in {"F", "B"}:
            continue
        recv = grouped.get((pid, stage, f"RECV_{operation}", microbatch), [])
        send = grouped.get((pid, stage, f"SEND_{operation}", microbatch), [])
        for sources, destinations in ((recv, computes), (computes, send)):
            if not sources or not destinations:
                continue
            pairs = _pair_nearest_blocks(sources, destinations)
            unmatched += len(sources) + len(destinations) - 2 * len(pairs)
            for source, destination in pairs:
                pair_flow = _annotation_flow_pair(
                    source,
                    destination,
                    pid_to_pp_rank,
                    "pp_compute_dependency",
                    next_flow_id,
                )
                flows.extend(pair_flow)
                unmatched += 2 if not pair_flow else 0
                next_flow_id += 1
    return flows, len(flows) // 2, unmatched, next_flow_id


def _unshard_dependency_flow_events(
    unshards: list[PPAnnotationBlock],
    blocks: list[PPAnnotationBlock],
    pid_to_pp_rank: dict[int, int],
    first_flow_id: int,
) -> tuple[list[dict[str, Any]], int, int]:
    """Connect each unshard to the first same-stage compute that follows it."""

    computes: dict[tuple[int, int], list[PPAnnotationBlock]] = defaultdict(list)
    for block in blocks:
        if block.operation in {"F", "B"}:
            computes[(block.pid, block.stage)].append(block)
    for values in computes.values():
        values.sort(key=lambda block: (block.start, block.end))

    flows = []
    unmatched = 0
    next_flow_id = first_flow_id
    for unshard in unshards:
        destination = next(
            (
                block
                for block in computes.get((unshard.pid, unshard.stage), [])
                if block.start >= unshard.start
            ),
            None,
        )
        if destination is None:
            unmatched += 1
            continue
        pair_flow = _annotation_flow_pair(
            unshard,
            destination,
            pid_to_pp_rank,
            "pp_unshard_dependency",
            next_flow_id,
        )
        flows.extend(pair_flow)
        if not pair_flow:
            unmatched += 1
        next_flow_id += 1
    return flows, len(flows) // 2, unmatched


def _rank_local_flow_events(
    blocks: list[PPAnnotationBlock],
    unshards: list[PPAnnotationBlock],
    pid_to_pp_rank: dict[int, int],
    first_flow_id: int,
) -> tuple[list[dict[str, Any]], int, int, int, int]:
    """Build compute and unshard dependency flows within one PP rank."""

    local, local_pairs, local_unmatched, next_flow_id = _local_dependency_flow_events(
        blocks, pid_to_pp_rank, first_flow_id
    )
    unshard, unshard_pairs, unshard_unmatched = _unshard_dependency_flow_events(
        unshards, blocks, pid_to_pp_rank, next_flow_id
    )
    return (
        local + unshard,
        local_pairs,
        local_unmatched,
        unshard_pairs,
        unshard_unmatched,
    )


def _single_trace_pp_rank(trace: dict[str, Any]) -> int:
    """Return the trace's PP rank, or zero when rank metadata is absent."""

    try:
        global_rank = global_rank_for_trace(trace)
        return pp_rank_mapping([trace])[global_rank]
    except ValueError:
        return 0


def add_single_rank_pp_flows(trace: dict[str, Any], summary: dict[str, Any]) -> None:
    """Add rank-local PP dependency arrows to a compacted trace."""

    events = trace["traceEvents"]
    pp_rank = _single_trace_pp_rank(trace)
    pid_to_pp_rank = {
        int(event["pid"]): pp_rank
        for event in events
        if isinstance(event.get("pid"), int)
    }
    blocks = _pp_annotation_blocks(events)
    unshards = _unshard_annotation_blocks(events)
    (
        flows,
        local_pairs,
        local_unmatched,
        unshard_pairs,
        unshard_unmatched,
    ) = _rank_local_flow_events(blocks, unshards, pid_to_pp_rank, 1_000_000_000_000)
    events.extend(flows)
    flow_summary = {
        "pp_rank": pp_rank,
        "pp_compute_dependency_pairs": local_pairs,
        "pp_compute_dependency_unmatched": local_unmatched,
        "pp_unshard_compute_pairs": unshard_pairs,
        "pp_unshard_compute_unmatched": unshard_unmatched,
    }
    trace["cuda_graph_pp_local_flows"] = flow_summary
    summary.update(flow_summary)


def communication_flow_events(
    events: list[dict[str, Any]], pid_to_pp_rank: dict[int, int]
) -> tuple[list[dict[str, Any]], int, int, int, int, int, int]:
    """Build cross-rank and rank-local PP annotation flows."""

    blocks = _pp_annotation_blocks(events)
    unshards = _unshard_annotation_blocks(events)
    (
        send_recv,
        send_recv_pairs,
        send_recv_unmatched,
        next_flow_id,
    ) = _send_recv_flow_events(blocks, pid_to_pp_rank, 1_000_000_000_000)
    (
        local,
        local_pairs,
        local_unmatched,
        unshard_pairs,
        unshard_unmatched,
    ) = _rank_local_flow_events(blocks, unshards, pid_to_pp_rank, next_flow_id)
    return (
        send_recv + local,
        send_recv_pairs,
        send_recv_unmatched,
        local_pairs,
        local_unmatched,
        unshard_pairs,
        unshard_unmatched,
    )
