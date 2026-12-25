"""Join independent trace investigations to benchmark arms after scoring."""

from pathlib import Path

from autoresearch.common.json_io import json_fingerprint, read_json
from autoresearch.common.validation import exact_fields, required_mapping, required_text

from .benchmark_arms import arm_identity, claim_artifact, validate_environment

BINDING_FIELDS = {
    "version",
    "task_id",
    "arm_id",
    "boundary",
    "workload",
    "environment",
    "code_revision",
    "config_hash",
    "manifest",
    "manifest_sha256",
}


def review_profiles(record: dict, summary: dict, paths: list[Path]) -> dict:
    """Require original files and matching identities. Never consume reported findings."""
    if summary.get("version") != 2:
        raise ValueError("Profile evidence requires Benchmark v2")
    try:
        from autoresearch.profile_analyzer.diagnosis import diagnose
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        raise ValueError("Profile evidence requires NumPy (.[profiler])") from exc
    arms = {arm["id"]: arm for arm in record["arms"]}
    artifacts = {
        row["artifact_id"]
        for windows in summary.get("evidence", {}).values()
        for row in windows
    }
    digests = set()
    reports = {}
    for path in paths:
        link = exact_fields(read_json(path), BINDING_FIELDS, "profile binding")
        if type(link["version"]) is not int or link["version"] != 1:
            raise ValueError("Expected profile binding version 1")
        key = required_text(link["arm_id"], "arm_id")
        if key not in arms or key in reports:
            raise ValueError("Expected one profile per distinct benchmark arm")
        arm = arms[key]
        environment = validate_environment(link["environment"])
        if (
            arm_identity(link) != arm_identity(arm)
            or environment != arm["environment"]
            or link["task_id"] != record["task_id"]
            or link["workload"] != record["workload"]
            or link["boundary"] != record["measurement"]["boundary"]
        ):
            raise ValueError(f"Trace binding differs from {key} benchmark contract")
        source = path.parent / required_text(link["manifest"], "manifest")
        manifest = required_mapping(read_json(source), "trace manifest")
        if json_fingerprint(manifest) != link["manifest_sha256"]:
            raise ValueError("Trace manifest digest mismatch")
        if manifest.get("world_size") != environment["device_count"]:
            raise ValueError("Trace world_size differs from benchmark device count")
        report = diagnose(manifest, source.parent)
        for trace in report["traces"]:
            claim_artifact(artifacts, trace["artifact_id"], "trace artifact_id")
            if trace["sha256"] in digests:
                raise ValueError("Reused raw trace content")
            digests.add(trace["sha256"])
        reports[key] = report
    return reports
