"""Verify complete, immutable rank inputs for Level1 MoE diagnosis."""

import hashlib
import re
from pathlib import Path

from autoresearch.common.json_io import json_fingerprint, read_json
from autoresearch.common.validation import exact_fields, required_mapping, required_text
from autoresearch.profile_analyzer.trace_io import iter_trace, original_file

from .hccl_exchange import build_plan
from .inputs import input_digest
from .moe_diagnosis import summarize_profile
from .moe_events import trace_steps

FORMAT = "ascend-moe-level1-v1"


def profile_plan(config, output):
    required_mapping(config, "profile configuration")
    fields = {"mode", "send", "hidden", "moe"} | ({"revision", "nodes"} & config.keys())
    exact_fields(config, fields, "profile configuration")
    if config["mode"] != "hccl":
        raise ValueError("profiling requires hccl mode")
    if "revision" in config:
        required_text(config["revision"], "revision")
    opts = required_mapping(config["moe"], "moe")
    plan = build_plan(
        config["send"], config["hidden"], "hccl", config.get("nodes", 1), opts
    )
    if opts.get("windows", 1) != 1:
        raise ValueError("profiling requires a single window")
    if opts["soak_seconds"]:
        raise ValueError("profiling requires soak_seconds=0")
    return {**plan, "trace_dir": str(output), "profile_sha256": input_digest(config)}


def _read_ranks(plan):
    ranks = []
    traces = []
    hashes = set()
    event_hashes = set()
    captures = set()
    root = Path(plan["trace_dir"])
    world = len(plan["send"])
    expected = {f"rank{rank}" for rank in range(world)}
    if any(
        p.name not in expected and re.fullmatch(r"rank[0-9]+", p.name)
        for p in root.iterdir()
    ):
        raise ValueError("Unexpected rank directory in profile")
    for rank in range(world):
        directory = root / f"rank{rank}"
        metadata = directory / "metadata.json"
        with original_file(metadata, rank) as metadata_sha:
            row = required_mapping(read_json(metadata), "profile metadata")
        capture = row.get("capture_id")
        if "capture_id" in row and (
            not isinstance(capture, str) or not re.fullmatch(r"[0-9a-f]{32}", capture)
        ):
            raise ValueError("Invalid capture_id")
        row.pop("capture_id", None)
        captures.add(capture)
        if (
            len(captures) != 1
            or type(row.get("rank")) is not int
            or row != {"rank": rank, "input_sha256": plan["profile_sha256"]}
        ):
            raise ValueError(f"rank {rank}: mismatched profile metadata")
        files = list(directory.glob("*/ASCEND_PROFILER_OUTPUT/trace_view.json"))
        if len(files) != 1:
            raise ValueError(f"rank {rank}: expected exactly one trace")
        path = files[0]
        with original_file(path, rank) as checksum:
            if checksum in hashes:
                raise ValueError(f"rank {rank}: duplicate raw trace")
            hashes.add(checksum)
            digest = hashlib.sha256()
            try:
                rows = trace_steps(
                    iter_trace(path, {}, bare=True, event_digest=digest),
                    plan["moe"]["steps"],
                )
            except ValueError as exc:
                raise ValueError(f"rank {rank}: {exc}") from exc
        events_sha256 = digest.hexdigest()
        if events_sha256 in event_hashes:
            raise ValueError(f"rank {rank}: duplicate raw trace events")
        event_hashes.add(events_sha256)
        eager = plan["moe"].get("execution", "eager") == "eager"
        if any((row["max_host_alltoall_us"] is not None) != eager for row in rows):
            raise ValueError(f"rank {rank}: unexpected eager host calls")
        traces.append(
            {
                "rank": rank,
                "path": path.relative_to(root).as_posix(),
                "sha256": checksum,
                "events_sha256": events_sha256,
                "metadata_sha256": metadata_sha,
                "artifact_id": f"ascend-moe/{checksum}",
            }
        )
        ranks.append({"rank": rank, "source": str(path), "steps": rows})
    return ranks, traces, captures.pop()


def analyze(plan):
    """Keep the original rank-major layout and add small cross-rank summaries."""
    ranks, _, capture = _read_ranks(plan)
    diagnosis = summarize_profile(plan, ranks)
    for step in diagnosis["steps"]:
        del step["ranks"]
    return {
        "status": "passed",
        "capture_id": capture,
        "ranks": ranks,
        "diagnosis": diagnosis,
    }


def _manifest(config, traces, capture):
    return {
        "format": FORMAT,
        "version": 1,
        "world_size": len(traces),
        "time_unit": "us",
        "config": config,
        "capture_id": capture,
        # Keep the original v1 manifest byte contract. The event digest is
        # derived from verified files, never supplied by the caller.
        "traces": [
            {key: value for key, value in trace.items() if key != "events_sha256"}
            for trace in traces
        ],
    }


def make_manifest(config, plan):
    _, traces, capture = _read_ranks(plan)
    return _manifest(config, traces, capture)


def diagnose_manifest(manifest, root):
    if manifest["format"] != FORMAT:
        raise ValueError("Unknown trace manifest format")
    config = required_mapping(manifest.get("config"), "profile configuration")
    plan = profile_plan(config, root)
    # Discover actual rank files again, never trust a supplied list or cached analysis.
    ranks, traces, capture = _read_ranks(plan)
    digest = json_fingerprint(manifest)
    if digest != json_fingerprint(_manifest(config, traces, capture)):
        raise ValueError("MoE manifest or original file SHA-256 mismatch")
    for rank, source in zip(ranks, traces, strict=True):
        rank["source"] = source["artifact_id"]
    return {
        "schema": "profile_analyzer/diagnosis-v1",
        "format": FORMAT,
        "manifest_sha256": digest,
        "capture_id": capture,
        "traces": traces,
        **summarize_profile(plan, ranks),
    }
