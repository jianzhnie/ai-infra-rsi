"""Recompute aligned step diagnoses from pinned, original rank traces."""

import hashlib
from pathlib import Path

from autoresearch.common.json_io import json_fingerprint
from autoresearch.common.validation import (
    exact_fields,
    nonnegative_integer,
    require_list_size,
    required_identifier,
    required_text,
    unique_records,
)
from autoresearch.performance.findings import aligned_rank_times, validate_findings

from . import trace_io
from .bottlenecks import bottleneck
from .kernel_events import KernelEvents


def _rank_windows(row, root, world, steps, kernels):
    try:
        from . import parse
        from .critical_path import Dependencies
        from .decompose import Rank
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        raise ValueError("GPU trace diagnosis requires NumPy (.[profiler])") from exc

    path = root / required_text(row["path"], "trace path")
    expected = required_text(row["sha256"], "trace SHA-256")
    # Both caches omit the original event indices needed for auditing.
    with trace_io.original_file(path, row["rank"], expected):
        top = {}
        dependencies = Dependencies()
        digest = hashlib.sha256()
        events = trace_io.iter_trace(path, top, event_digest=digest)
        if kernels is not None:
            events = kernels.track(row["rank"], events)
        meta, arrays = parse.extract_events(dependencies.track(events), top, str(path))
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
    return results, digest.hexdigest()


def diagnose(manifest: dict, root: Path) -> dict:
    if isinstance(manifest, dict) and "format" in manifest:
        from autoresearch.ascend.moe_manifest import diagnose_manifest

        return diagnose_manifest(manifest, root)
    fields = {"version", "world_size", "time_unit", "steps", "traces"}
    if isinstance(manifest, dict) and "kernel_events" in manifest:
        fields.add("kernel_events")
    exact_fields(manifest, fields, "trace manifest")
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
        required_identifier(row["artifact_id"], "artifact_id")
    if len(sources) != world or {s["rank"] for s in sources} != set(range(world)):
        raise ValueError("Expected exactly one trace per rank")
    sources.sort(key=lambda row: row["rank"])
    kernels = (
        KernelEvents(manifest["kernel_events"], world, steps)
        if "kernel_events" in manifest
        else None
    )
    by_rank = []
    traces = []
    for source in sources:
        windows, digest = _rank_windows(source, root, world, steps, kernels)
        by_rank.append(windows)
        trace = {k: source[k] for k in ("rank", "artifact_id", "sha256")}
        traces.append({**trace, "events_sha256": digest})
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
        "traces": traces,
        "steps": aligned,
        **({"kernel_events": kernels.report(aligned)} if kernels is not None else {}),
    }
