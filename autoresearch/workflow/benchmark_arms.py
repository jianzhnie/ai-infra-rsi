"""Benchmark metric units, environment fingerprints and paired sample validation."""

import dataclasses
import re

from autoresearch.common.json_io import json_fingerprint as environment_fingerprint
from autoresearch.common.stats import summarize_samples
from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    nonnegative_integer,
    required_identifier,
    required_mapping,
    required_text,
)
from autoresearch.performance import moe_windows
from autoresearch.performance.evidence import recompute_windows

METRIC_REGISTRY = {
    "effective_tokens_per_second": (("tokens/s",), False),
    "mfu": (("ratio",), False),
    "goodput": (("requests/s",), True),
    "accepted_samples_per_second": (("samples/s",), True),
    "latency": (("ns", "us", "ms", "s"), False),
    "peak_memory_bytes": (("bytes",), True),
}
_ENVIRONMENT_FIELDS = {
    "device",
    "device_count",
    "topology",
    "driver",
    "runtime",
    "compiler",
    "framework",
}


def validate_environment(value: object) -> dict:
    environment = exact_fields(value, _ENVIRONMENT_FIELDS, "Environment")
    for field in sorted(_ENVIRONMENT_FIELDS - {"device_count"}):
        required_identifier(environment[field], f"environment {field}")
    nonnegative_integer(environment["device_count"], "device_count", positive=True)
    return environment


def arm_identity(arm: dict) -> tuple[str, str]:
    """A hexadecimal configuration digest identifies bytes independent of case."""
    revision = required_identifier(arm["code_revision"], "code_revision")
    digest = required_text(arm["config_hash"], "config_hash")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("config_hash must be a SHA-256 hex digest")
    return revision, digest.lower()


def claim_artifact(artifacts: set[str], value, field: str) -> None:
    artifact = required_identifier(value, field)
    if artifact in artifacts:
        raise ValueError(f"Duplicate screen or confirmation evidence: {artifact}")
    artifacts.add(artifact)


def check_binding(record, arm, link, source):
    """The task and arm must both match, independent of diagnostic file format."""
    environment = validate_environment(source["environment"])
    if (
        arm_identity(source) != arm_identity(arm)
        or environment != arm["environment"]
        or link["task_id"] != record["task_id"]
        or link["workload"] != record["workload"]
        or link["boundary"] != record["measurement"]["boundary"]
    ):
        raise ValueError(
            f"Diagnostic binding differs from {arm['id']} benchmark contract"
        )
    return environment


@dataclasses.dataclass
class EvidenceIndex:
    """One namespace for a benchmark or the entire set of serial searches."""

    ids: set[str] = dataclasses.field(default_factory=set)
    environments: dict[str, str] = dataclasses.field(default_factory=dict)
    logs: dict[str, str] = dataclasses.field(default_factory=dict)

    def register(self, arms: list[dict], receipts: dict) -> dict[str, str]:
        fingerprints = {}
        # Snapshots are reusable only as environment evidence.
        for arm in arms:
            snapshot = required_identifier(
                arm["environment_artifact"], "environment_artifact"
            )
            fingerprint = environment_fingerprint(arm["environment"])
            fingerprints[arm["id"]] = fingerprint
            if snapshot not in self.environments:
                claim_artifact(self.ids, snapshot, "environment_artifact")
                self.environments[snapshot] = fingerprint
            elif self.environments[snapshot] != fingerprint:
                raise ValueError(
                    f"Conflicting environment for environment_artifact: {snapshot}"
                )
        for rows in receipts.values():
            for row in rows:
                key = row["artifact_id"]
                claim_artifact(self.ids, key, "artifact_id")
                # Independent low-resolution observations can coincide.
                first = self.logs.setdefault(row["log_sha256"], key)
                if first != key:
                    row["same_log_as"] = first
        return fingerprints


def evidence_ids(record, summary):
    return {arm["environment_artifact"] for arm in record["arms"]} | {
        row["artifact_id"]
        for windows in summary.get("evidence", {}).values()
        for row in windows
    }


def summarize_arms(
    arms,
    metric,
    constraints,
    measurement,
    *,
    evidence_index: EvidenceIndex | None = None,
):
    repeats = measurement["repeats"]
    receipts = {}
    required_constraints = {
        item["metric"] for item in constraints if item["metric"] != metric
    }
    units, allow_zero = METRIC_REGISTRY[metric]
    if not isinstance(arms, list) or len(arms) != 2:
        raise ValueError("v2 requires exactly baseline and candidate arms")
    summaries = {}
    environments = {}
    observed_constraints = {}
    identities = set()
    observed_units = set()
    for expected_id, arm in zip(("baseline", "candidate"), arms, strict=True):
        arm = required_mapping(arm, expected_id)
        required = {
            "id",
            "code_revision",
            "config_hash",
            "environment_artifact",
            "environment",
            "raw_metrics",
        }
        if set(arm) != required or arm["id"] != expected_id:
            raise ValueError(f"Invalid {expected_id} arm fields or id")
        identities.add(arm_identity(arm))
        environment = validate_environment(arm["environment"])
        environments[expected_id] = environment
        raw_metrics = required_mapping(arm["raw_metrics"], f"{expected_id} raw_metrics")
        if "evidence" in measurement:
            if metric == "latency" and raw_metrics.get("unit") != "ms":
                raise ValueError("Raw caller latency requires ms units")
            raw_metrics, rows = recompute_windows(
                raw_metrics,
                measurement["evidence"],
                environment["device_count"],
                metric,
            )
            receipts[expected_id] = rows
        if set(raw_metrics) != {"unit", "samples", "constraint_metrics"}:
            raise ValueError(f"Invalid {expected_id} raw_metrics fields")
        if raw_metrics["unit"] not in units:
            raise ValueError(f"{expected_id} samples require {'/'.join(units)} units")
        observed_units.add(raw_metrics["unit"])
        summaries[expected_id] = summarize_samples(
            raw_metrics["samples"], expected_id, allow_zero
        )
        constraint_metrics = required_mapping(
            raw_metrics["constraint_metrics"], f"{expected_id} constraint_metrics"
        )
        if set(constraint_metrics) != required_constraints:
            raise ValueError(
                f"{expected_id} constraint_metrics do not match constraints"
            )
        for constraint_metric, observed in constraint_metrics.items():
            finite_number(
                observed,
                f"{expected_id} {constraint_metric}",
                allow_zero=METRIC_REGISTRY[constraint_metric][1],
            )
        observed_constraints[expected_id] = constraint_metrics
        if summaries[expected_id]["count"] != repeats:
            raise ValueError(
                f"{expected_id} sample count must equal measurement repeats"
            )
    if measurement.get("evidence", {}).get("format") == moe_windows.FORMAT:
        moe_windows.check_arms(arms, receipts, measurement["warmup"])
    if len(observed_units) != 1:
        raise ValueError("Baseline and candidate must use the same unit")
    if len(identities) != 2:
        raise ValueError("Arms must differ in code_revision or config_hash")
    for field in _ENVIRONMENT_FIELDS:
        if environments["baseline"][field] != environments["candidate"][field]:
            raise ValueError(f"Arm environments differ in {field}")
    index = evidence_index if evidence_index is not None else EvidenceIndex()
    fingerprints = index.register(arms, receipts)
    return summaries, observed_constraints, fingerprints, receipts
