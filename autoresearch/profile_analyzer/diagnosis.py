"""Recompute aligned step diagnoses from pinned, original rank traces."""

import hashlib
from pathlib import Path

from autoresearch.common.json_io import json_fingerprint
from autoresearch.common.validation import (
    exact_fields,
    nonnegative_integer,
    require_list_size,
    required_text,
    unique_records,
)
from autoresearch.performance.findings import aligned_rank_times, validate_findings

from . import parse, trace_io
from .bottlenecks import bottleneck
from .critical_path import Dependencies
from .decompose import Rank


def _rank_windows(row, root, world, steps):
    path = root / required_text(row["path"], "trace path")
    before = parse._stat_key(path)
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != row["sha256"]:
        raise ValueError(f"Trace SHA-256 mismatch for rank {row['rank']}")
    # Always reopen the original. Neither level of the exploratory cache can
    # establish provenance, and the raw event indices are needed for auditing.
    top = {}
    dependencies = Dependencies()
    meta, arrays = parse.extract_events(
        dependencies.track(trace_io.iter_trace(path, top)), top, str(path)
    )
    if before != parse._stat_key(path):
        raise ValueError("Trace changed while verifying raw evidence")
    if meta["display_copy"]:
        raise ValueError("Expected original trace, not a display copy")
    if meta["dist"]["rank"] != row["rank"] or meta["dist"]["world_size"] != world:
        raise ValueError("Original rank or world_size differs from manifest")
    rank = Rank(meta, arrays)
    if rank.other_device_events:
        raise ValueError("Expected a single GPU per rank")
    windows = {w["step"]: w for w in rank.windows()}
    results = []
    previous_end = None
    for step in steps:
        name = f"ProfilerStep#{step}"
        if name not in windows:
            raise ValueError(f"Missing {name} on rank {row['rank']}")
        window = windows[name]
        if previous_end is not None and window["t0"] < previous_end:
            raise ValueError("Manifest step order differs from trace order")
        previous_end = window["t1"]
        summary = rank.analyze_window(window, dependencies=dependencies)
        if not summary["conservation"]["ok"]:
            raise ValueError(f"Step accounting mismatch on rank {row['rank']}")
        results.append(
            {
                "rank": row["rank"],
                "artifact_id": row["artifact_id"],
                "start_us": window["t0"],
                "end_us": window["t1"],
                "wall_us": summary["window"]["wall_us"],
                "gpu_busy_us": summary["gpu_busy_us"],
                "buckets_us": summary["buckets_us"],
                "critical_path": summary["critical_path"],
            }
        )
    return results


def diagnose(manifest: dict, root: Path) -> dict:
    exact_fields(
        manifest,
        {"version", "world_size", "time_unit", "steps", "traces"},
        "trace manifest",
    )
    if (
        type(manifest["version"]) is not int
        or manifest["version"] != 1
        or manifest["time_unit"] != "us"
    ):
        raise ValueError("Expected trace manifest v1 with microsecond timestamps")
    world = nonnegative_integer(manifest["world_size"], "world_size", positive=True)
    steps = manifest["steps"]
    require_list_size(steps, "steps", 1)
    for step in steps:
        nonnegative_integer(step, "step")
    if steps != sorted(set(steps)):
        raise ValueError("Expected unique increasing steps")
    sources = list(
        unique_records(
            manifest["traces"],
            {"rank", "path", "artifact_id", "sha256"},
            "trace",
            "artifact_id",
        )
    )
    for row in sources:
        nonnegative_integer(row["rank"], "rank")
        if row["artifact_id"] != row["artifact_id"].strip():
            raise ValueError("Unexpected whitespace in artifact_id")
    if len(sources) != world or {s["rank"] for s in sources} != set(range(world)):
        raise ValueError("Expected exactly one trace per rank")
    sources.sort(key=lambda row: row["rank"])
    by_rank = [_rank_windows(s, root, world, steps) for s in sources]
    aligned = []
    findings = []
    for step, rows in zip(steps, zip(*by_rank, strict=True), strict=True):
        timing = aligned_rank_times({r["rank"]: r["wall_us"] for r in rows}, world)
        probes = []
        for rank in timing["slowest_ranks"]:
            detail, hypothesis = bottleneck(step, rows[rank])
            probes.append(detail)
            if hypothesis is not None:
                findings.append(hypothesis)
        aligned.append(
            {"step": step, **timing, "ranks": list(rows), "bottlenecks": probes}
        )
    return {
        "schema": "profile_analyzer/diagnosis-v1",
        "scope": "profiled_steps_only",
        "manifest_sha256": json_fingerprint(manifest),
        "findings": validate_findings({"version": 1, "findings": findings}),
        "traces": [
            {k: s[k] for k in ("rank", "artifact_id", "sha256")} for s in sources
        ],
        "steps": aligned,
    }
