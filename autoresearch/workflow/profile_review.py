"""Join independent trace investigations to benchmark arms after scoring."""

from pathlib import Path

from autoresearch.ascend.moe_manifest import FORMAT as MOE_PROFILE
from autoresearch.common.json_io import json_fingerprint, read_json
from autoresearch.common.validation import exact_fields, required_mapping, required_text
from autoresearch.performance import moe_windows
from autoresearch.profile_analyzer.diagnosis import diagnose

from .benchmark_arms import check_binding, claim_artifact, evidence_ids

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


def _moe_signature(config):
    # The active profiler length is independent of formal timing windows.
    opts = config["moe"]
    return (
        config.get("revision"),
        config.get("nodes", 1),
        config["send"],
        config["hidden"],
        opts["warmup"],
        opts.get("routing", "fixed"),
        opts.get("execution", "eager"),
        opts.get("sync", "device"),
    )


def review_profiles(record: dict, summary: dict, paths: list[Path]) -> dict:
    """Require original files and matching identities. Never consume reported findings."""
    if summary.get("version") != 2:
        raise ValueError("Profile evidence requires Benchmark v2")
    arms = {arm["id"]: arm for arm in record["arms"]}
    artifacts = evidence_ids(record, summary)
    digests = set()
    event_digests = set()
    captures = set()
    reports = {}
    for path in paths:
        link = exact_fields(read_json(path), BINDING_FIELDS, "profile binding")
        if type(link["version"]) is not int or link["version"] != 1:
            raise ValueError("Expected profile binding version 1")
        key = required_text(link["arm_id"], "arm_id")
        if key not in arms or key in reports:
            raise ValueError("Expected one profile per distinct benchmark arm")
        arm = arms[key]
        environment = check_binding(record, arm, link, link)
        source = path.parent / required_text(link["manifest"], "manifest")
        manifest = required_mapping(read_json(source), "trace manifest")
        if json_fingerprint(manifest) != link["manifest_sha256"]:
            raise ValueError("Trace manifest digest mismatch")
        if manifest.get("world_size") != environment["device_count"]:
            raise ValueError("Trace world_size differs from benchmark device count")
        is_moe = (
            record["measurement"].get("evidence", {}).get("format")
            == moe_windows.FORMAT
        )
        if is_moe != (manifest.get("format") == MOE_PROFILE):
            raise ValueError("MoE traces require matching MoE forward evidence")
        report = diagnose(manifest, source.parent)
        if is_moe:
            capture = report["capture_id"]
            if capture is not None:
                if capture in captures:
                    raise ValueError("Reused MoE capture_id across benchmark arms")
                captures.add(capture)
            formal = arm["raw_metrics"]["windows"][0]["log"]["config"]
            if _moe_signature(manifest["config"]) != _moe_signature(formal):
                raise ValueError("MoE profile differs from arm configuration")
        # Equal activity on two ranks within a GPU run can be legitimate.
        # Compare normalized arrays only against previously bound arms.
        events = {trace["events_sha256"] for trace in report["traces"]}
        if not events.isdisjoint(event_digests):
            raise ValueError("Reused raw trace events across benchmark arms")
        event_digests.update(events)
        for trace in report["traces"]:
            claim_artifact(artifacts, trace["artifact_id"], "trace artifact_id")
            if trace["sha256"] in digests:
                raise ValueError("Reused raw trace content")
            digests.add(trace["sha256"])
        reports[key] = report
    return reports
