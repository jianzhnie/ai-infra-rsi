"""Join pinned device measurements only after the independent caller comparison."""

from pathlib import Path

from autoresearch.common.json_io import read_json
from autoresearch.common.validation import (
    exact_fields,
    required_text,
    unique_identifiers,
    unique_records,
)
from autoresearch.performance.kernels import compare_gemm

from .benchmark_arms import check_binding, claim_artifact, evidence_ids


def review_microbenchmark(record: dict, summary: dict, path: Path) -> dict:
    if summary.get("version") != 2:
        raise ValueError("Microbenchmark evidence requires Benchmark v2")
    link = exact_fields(
        read_json(path),
        {"version", "task_id", "workload", "boundary", "case_ids", "arms"},
        "microbenchmark binding",
    )
    if type(link["version"]) is not int or link["version"] != 1:
        raise ValueError("Expected microbenchmark binding version 1")
    cases = unique_identifiers(link["case_ids"], "case_ids")
    sources = {
        row["arm_id"]: row
        for row in unique_records(
            link["arms"],
            {
                "arm_id",
                "code_revision",
                "config_hash",
                "environment",
                "artifact_id",
                "path",
                "raw_sha256",
            },
            "microbenchmark arm",
            "arm_id",
        )
    }
    if set(sources) != {"baseline", "candidate"}:
        raise ValueError("Expected two distinct microbenchmark arms")

    artifacts = evidence_ids(record, summary)
    events = {}
    for key, profile in summary.get("profiles", {}).items():
        artifacts.update(t["artifact_id"] for t in profile["traces"])
        for event in profile.get("kernel_events", []):
            case = event["case_id"]
            if case not in cases:
                raise ValueError(f"Unknown trace microbenchmark case {case}")
            events.setdefault(case, {}).setdefault(key, []).append(event)
    raw = {}
    for arm in record["arms"]:
        key = arm["id"]
        source = sources[key]
        claim_artifact(artifacts, source["artifact_id"], "microbenchmark artifact_id")
        check_binding(record, arm, link, source)
        raw[key] = read_json(
            path.parent / required_text(source["path"], "microbenchmark path")
        )
    report = compare_gemm(raw["baseline"], raw["candidate"])
    for key, source in sources.items():
        run = report[key]
        if source["raw_sha256"] != run["raw_sha256"]:
            raise ValueError(f"{key} microbenchmark digest mismatch")
        if [row["case_id"] for row in run["cases"]] != link["case_ids"]:
            raise ValueError("Unexpected microbenchmark case order or coverage")
        env = source["environment"]
        observed = run["environment"]
        # A sharded caller can be investigated with a single-device GEMM.
        if observed["device_count"] not in (1, env["device_count"]) or any(
            observed[k] != env[k] for k in ("device", "runtime", "framework")
        ):
            raise ValueError("Microbenchmark hardware or software differs from arm")
        run["artifact_id"] = source["artifact_id"]
    if events:
        report["profile_events"] = events
    return report
