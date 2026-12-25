# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# docs/skill-catalog.md file.

"""Compact CUDA-graph replay streams without changing measured GPU slices.

CUDA graph replay can assign a distinct stream to each captured region, which
makes a PyTorch profiler trace difficult to read. The preferred repair is to
merge a separately captured recording trace, which restores the original
stream identities. When that recording trace is unavailable, this utility
packs replay slices into semantic visualization lanes while preserving their
names, timestamps, durations, and arguments.

The output is for visualization only. Performance analysis must continue to
use the unmodified trace, although interval metrics are unchanged because the
compactor does not alter measured slices.

Example:
    python3 -m autoresearch.profile_analyzer compact input.json.gz -o output.json.gz
    python3 -m autoresearch.profile_analyzer compact trace_directory --merge-pp-ranks
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autoresearch.common.validation import output_aliases_input

from .lane_packing import SLICE_CATEGORIES
from .pipeline_flows import (
    communication_flow_events,
    global_rank_for_trace,
    pp_rank_mapping,
)
from .replay_lanes import compact_trace, copy_events
from .trace_io import load_trace_json, require_trace_events


@dataclass(frozen=True)
class RankedTrace:
    """A compacted trace and its pipeline-rank identity."""

    pp_rank: int
    global_rank: int
    trace: dict[str, Any]


def _load_trace(path: Path) -> dict[str, Any]:
    trace = load_trace_json(path)
    if not isinstance(trace, dict):
        raise ValueError(f"{path}: expected an object with a traceEvents list")
    return trace


def _save_trace(trace: dict[str, Any], path: Path) -> None:
    """Write a JSON or gzip-compressed JSON trace.

    Args:
        trace: Parsed trace object.
        path: Destination ending in ``.json`` or ``.json.gz``.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as handle:
        json.dump(trace, handle, separators=(",", ":"))


def _aligned_trace_copy(
    trace: dict[str, Any], common_base_ns: int
) -> tuple[dict[str, Any], float]:
    """Align one trace to a shared Kineto absolute-time origin."""

    base_ns = trace.get("baseTimeNanoseconds")
    if not isinstance(base_ns, int):
        raise ValueError("PP trace is missing integer baseTimeNanoseconds")
    offset_us = (base_ns - common_base_ns) / 1000.0
    aligned = dict(trace)
    events = copy_events(require_trace_events(trace))
    for event in events:
        timestamp = event.get("ts")
        if isinstance(timestamp, int | float):
            event["ts"] = timestamp + offset_us
    aligned["traceEvents"] = events
    aligned["baseTimeNanoseconds"] = common_base_ns
    return aligned, offset_us


def _ranked_compacted_traces(
    traces: list[dict[str, Any]],
) -> tuple[list[RankedTrace], int, dict[int, float], dict[int, dict[str, Any]]]:
    """Compact and align traces, then attach their PP-rank identities."""

    if len(traces) < 2:
        raise ValueError("merging PP traces requires at least two trace files")
    bases = []
    for trace in traces:
        base = trace.get("baseTimeNanoseconds")
        if not isinstance(base, int):
            raise ValueError("all PP traces must contain integer baseTimeNanoseconds")
        bases.append(base)
    common_base_ns = min(bases)
    pp_ranks = pp_rank_mapping(traces)
    offsets = {}
    summaries = {}
    ranked = []
    for trace in traces:
        global_rank = global_rank_for_trace(trace)
        compacted, summaries[global_rank] = compact_trace(
            trace, include_local_pp_flows=False
        )
        aligned, offsets[global_rank] = _aligned_trace_copy(compacted, common_base_ns)
        ranked.append(RankedTrace(pp_ranks[global_rank], global_rank, aligned))
    return (
        sorted(ranked, key=lambda item: item.pp_rank),
        common_base_ns,
        offsets,
        summaries,
    )


def _ranked_events(
    ranked: RankedTrace, first_pid: int
) -> tuple[list[dict[str, Any]], int, dict[int, int]]:
    """Give one trace unique process IDs and PP-rank-prefixed track names."""

    events = copy_events(ranked.trace["traceEvents"])
    pids = {event["pid"] for event in events if isinstance(event.get("pid"), int)}
    gpu_pids = {
        event["pid"]
        for event in events
        if event.get("cat") in SLICE_CATEGORIES and isinstance(event.get("pid"), int)
    }
    ordered_pids = sorted(pids, key=lambda pid: (pid in gpu_pids, pid))
    pid_map = {pid: first_pid + index for index, pid in enumerate(ordered_pids)}
    flow_ids = {}
    retained = []
    for event in events:
        old_pid = event.get("pid")
        if isinstance(old_pid, int):
            event["pid"] = pid_map[old_pid]
        if event.get("ph") in {"s", "t", "f"} and "id" in event:
            source_id = json.dumps(event["id"], sort_keys=True, separators=(",", ":"))
            if source_id not in flow_ids:
                flow_ids[source_id] = (ranked.pp_rank + 1) * 1_000_000_000 + len(
                    flow_ids
                )
            event["id"] = flow_ids[source_id]
        if event.get("ph") == "M" and event.get("name") == "process_sort_index":
            continue
        if event.get("ph") == "M" and event.get("name") in {
            "process_name",
            "thread_name",
        }:
            name = event.get("args", {}).get("name")
            if isinstance(name, str):
                event["args"]["name"] = f"PP rank {ranked.pp_rank} | {name}"
        retained.append(event)
    pid_to_pp_rank = dict.fromkeys(pid_map.values(), ranked.pp_rank)
    retained.extend(_rank_process_metadata(ranked, ordered_pids, pid_map, gpu_pids))
    return retained, first_pid + len(pid_map), pid_to_pp_rank


def _rank_process_metadata(
    ranked: RankedTrace,
    ordered_pids: list[int],
    pid_map: dict[int, int],
    gpu_pids: set[int],
) -> list[dict[str, Any]]:
    """Order every process by PP rank and identify otherwise unnamed processes."""

    metadata = []
    for index, old_pid in enumerate(ordered_pids):
        pid = pid_map[old_pid]
        role = "GPU" if old_pid in gpu_pids else f"process {old_pid}"
        metadata.extend(
            (
                {
                    "name": "process_name",
                    "ph": "M",
                    "pid": pid,
                    "tid": 0,
                    "args": {
                        "name": (
                            f"PP rank {ranked.pp_rank} "
                            f"(global rank {ranked.global_rank}) | {role}"
                        )
                    },
                },
                {
                    "name": "process_sort_index",
                    "ph": "M",
                    "pid": pid,
                    "tid": 0,
                    "args": {"sort_index": ranked.pp_rank * 1000 + index},
                },
            )
        )
    return metadata


def merge_pp_traces(
    traces: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compact and merge PP-rank traces into one aligned Perfetto timeline."""

    ranked, common_base_ns, offsets, compaction = _ranked_compacted_traces(traces)
    events = []
    pid_to_pp_rank = {}
    next_pid = 1
    for item in ranked:
        rank_events, next_pid, rank_pid_map = _ranked_events(item, next_pid)
        events.extend(rank_events)
        pid_to_pp_rank.update(rank_pid_map)
    (
        flows,
        flow_pairs,
        unmatched,
        local_pairs,
        local_unmatched,
        unshard_pairs,
        unshard_unmatched,
    ) = communication_flow_events(events, pid_to_pp_rank)
    events.extend(flows)
    merged = dict(ranked[0].trace)
    merged["traceEvents"] = events
    merged["baseTimeNanoseconds"] = common_base_ns
    merged["traceName"] = "Merged pipeline-parallel CUDA graph trace"
    merged["distributedInfo"] = {
        "backend": ranked[0].trace.get("distributedInfo", {}).get("backend"),
        "ranks": [item.global_rank for item in ranked],
        "pp_rank_count": len(ranked),
    }
    summary = {
        "time_alignment": "baseTimeNanoseconds",
        "time_offsets_us": offsets,
        "pp_ranks": [
            {"pp_rank": item.pp_rank, "global_rank": item.global_rank}
            for item in ranked
        ],
        "pp_send_recv_pairs": flow_pairs,
        "pp_send_recv_unmatched": unmatched,
        "pp_compute_dependency_pairs": local_pairs,
        "pp_compute_dependency_unmatched": local_unmatched,
        "pp_unshard_compute_pairs": unshard_pairs,
        "pp_unshard_compute_unmatched": unshard_unmatched,
        "per_rank_compaction": compaction,
    }
    merged["cuda_graph_pp_merge"] = summary
    return merged, summary


def _default_output(input_path: Path) -> Path:
    """Derive a compacted trace path from an input path.

    Args:
        input_path: Source trace path.

    Returns:
        Sibling path ending in ``_compacted.json[.gz]``.
    """

    name = input_path.name
    if name.endswith(".json.gz"):
        name = name[: -len(".json.gz")] + "_compacted.json.gz"
    elif name.endswith(".json"):
        name = name[: -len(".json")] + "_compacted.json"
    else:
        name += "_compacted.json.gz"
    return input_path.with_name(name)


def _rank_trace_paths(input_path: Path) -> list[Path]:
    """Find unprocessed rank traces in a directory or beside one trace."""

    if not input_path.exists():
        raise ValueError(f"missing trace input: {input_path}")
    directory = input_path if input_path.is_dir() else input_path.parent
    paths = set(directory.glob("rank*_trace.json.gz"))
    paths.update(directory.glob("rank*_trace.json"))
    rank_pattern = re.compile(r"rank(?P<rank>\d+)_trace\.json(?:\.gz)?$")

    def rank(path: Path) -> int:
        match = rank_pattern.fullmatch(path.name)
        if match is None:
            raise ValueError(f"invalid PP trace filename: {path.name}")
        return int(match.group("rank"))

    ranked_paths = sorted(paths, key=rank)
    if len(ranked_paths) < 2:
        raise ValueError(f"found fewer than two rank traces in {directory}")
    return ranked_paths


def _default_merged_output(input_path: Path) -> Path:
    """Return the default merged output beside the input rank traces."""

    directory = input_path if input_path.is_dir() else input_path.parent
    return directory / "pp_traces_merged_compacted.json.gz"


def main(argv: list[str]) -> None:
    """Run CUDA graph stream compaction and print verification results."""

    parser = argparse.ArgumentParser(
        prog="python3 -m autoresearch.profile_analyzer compact", description=__doc__
    )
    parser.add_argument(
        "input",
        type=Path,
        help="PyTorch trace, or a rank-trace directory with --merge-pp-ranks",
    )
    parser.add_argument("-o", "--output", type=Path, help="Compacted trace path")
    parser.add_argument(
        "--merge-pp-ranks",
        action="store_true",
        help="Compact and merge sibling rank*_trace.json[.gz] PP traces",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing output"
    )
    args = parser.parse_args(argv)

    output = args.output or (
        _default_merged_output(args.input)
        if args.merge_pp_ranks
        else _default_output(args.input)
    )
    if output.exists() and not args.overwrite:
        parser.error(f"output already exists: {output}; pass --overwrite to replace it")
    try:
        input_paths = (
            _rank_trace_paths(args.input) if args.merge_pp_ranks else [args.input]
        )
        if output_aliases_input(output, [args.input, *input_paths]):
            parser.error(
                "output must not replace an input trace, even with --overwrite"
            )
        if args.merge_pp_ranks:
            compacted, summary = merge_pp_traces(
                [_load_trace(path) for path in input_paths]
            )
            inputs: str | list[str] = [str(path) for path in input_paths]
        else:
            if args.input.is_dir():
                parser.error("input must be a trace file without --merge-pp-ranks")
            compacted, summary = compact_trace(_load_trace(args.input))
            inputs = str(args.input)
        _save_trace(compacted, output)
    except (OSError, EOFError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"input": inputs, "output": str(output), **summary}, indent=2))
