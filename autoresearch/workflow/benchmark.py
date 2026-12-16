"""Validate paired benchmark samples and a non-sensitive environment record."""

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Literal, TypedDict

from autoresearch.decisions import comparison_decision
from autoresearch.stats import ratio
from autoresearch.validation import (
    exact_fields,
    finite_number,
    nonnegative_integer,
    required_text,
)


class BenchmarkEnvironment(TypedDict):
    device: str
    device_count: int
    topology: str
    driver: str
    runtime: str
    compiler: str
    framework: str


class BenchmarkArm(TypedDict):
    revision: str
    samples: list[int | float]


class BenchmarkRecord(TypedDict):
    version: Literal[1]
    task_id: str
    command: str
    metric: Literal["latency"]
    unit: Literal["ns", "us", "ms", "s"]
    timing_boundary: str
    cache: str
    graph: str
    workload: str
    warmup: int
    environment: BenchmarkEnvironment
    baseline: BenchmarkArm
    candidate: BenchmarkArm


class SampleStatistics(TypedDict):
    median: float
    min: float
    max: float
    count: int


class BenchmarkSummary(TypedDict):
    baseline: SampleStatistics
    candidate: SampleStatistics
    environment_sha256: str
    latency_speedup: float


def validate(value: BenchmarkRecord) -> dict[str, object]:
    if (
        not isinstance(value, dict)
        or type(value.get("version")) is not int
        or value["version"] not in (1, 2)
    ):
        raise ValueError("Expected benchmark version 1 or 2")
    if value["version"] == 2:
        return _validate_v2(value)
    return _validate_v1(value)


def _validate_v1(value: BenchmarkRecord) -> dict[str, object]:
    for field in (
        "task_id",
        "command",
        "metric",
        "unit",
        "timing_boundary",
        "cache",
        "graph",
        "workload",
    ):
        required_text(value.get(field), field)
    if value["metric"] != "latency":
        raise ValueError("This format currently supports latency only")
    if value["unit"] not in _METRIC_REGISTRY["latency"][0]:
        raise ValueError("Latency samples require ns/us/ms/s units")
    nonnegative_integer(value.get("warmup"), "warmup")
    environment = _validate_environment(value.get("environment"))
    measurements: dict[str, SampleStatistics] = {}
    for arm in ("baseline", "candidate"):
        record = _require_mapping(value.get(arm), arm)
        required_text(record.get("revision"), f"{arm} revision")
        measurements[arm] = _statistics(
            record.get("samples"), arm, allow_zero=False, minimum=2
        )
    if value["baseline"]["revision"] == value["candidate"]["revision"]:
        raise ValueError("Baseline and candidate revisions must differ")
    return {
        "baseline": measurements["baseline"],
        "candidate": measurements["candidate"],
        "environment_sha256": _environment_fingerprint(environment),
        "latency_speedup": measurements["baseline"]["median"]
        / measurements["candidate"]["median"],
    }


_METRIC_REGISTRY = {
    "effective_tokens_per_second": (("tokens/s",), False),
    "mfu": (("ratio",), False),
    "goodput": (("requests/s",), True),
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


def _require_mapping(value, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _validate_environment(value: object) -> dict:
    environment = exact_fields(value, _ENVIRONMENT_FIELDS, "Environment")
    for field in sorted(_ENVIRONMENT_FIELDS - {"device_count"}):
        required_text(environment[field], f"environment {field}")
    nonnegative_integer(environment["device_count"], "device_count", positive=True)
    return environment


def _require_strings(value: dict, fields: set[str], label: str) -> None:
    exact_fields(value, fields, label)
    for field in sorted(fields):
        required_text(value[field], f"{label} {field}")


def _statistics(
    samples: list, label: str, allow_zero: bool, *, minimum: int = 3
) -> SampleStatistics:
    if not isinstance(samples, list) or len(samples) < minimum:
        raise ValueError(f"{label} requires at least {minimum} samples")
    for sample in samples:
        finite_number(sample, f"{label} sample", allow_zero=allow_zero)
    return {
        "median": statistics.median(samples),
        "min": min(samples),
        "max": max(samples),
        "count": len(samples),
    }


def _environment_fingerprint(environment: dict) -> str:
    encoded = json.dumps(
        environment, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _validate_v2(value: dict) -> dict[str, object]:
    required_text(value.get("task_id"), "task_id")
    objective = _require_mapping(value.get("objective"), "objective")
    metric = required_text(objective.get("metric"), "objective metric")
    if metric not in _METRIC_REGISTRY:
        raise ValueError(f"Unsupported objective metric: {metric!r}")
    if objective.get("direction") not in ("maximize", "minimize"):
        raise ValueError("objective direction must be maximize or minimize")
    units, allow_zero = _METRIC_REGISTRY[metric]
    acceptance = _require_mapping(
        objective.get("acceptance", {}), "objective acceptance"
    )
    if set(acceptance) - {"minimum_relative_improvement", "max_relative_spread"}:
        raise ValueError("Unknown objective acceptance field")
    minimum_improvement = finite_number(
        acceptance.get("minimum_relative_improvement", 0),
        "minimum_relative_improvement",
        allow_zero=True,
    )
    max_spread = acceptance.get("max_relative_spread")
    if max_spread is not None:
        max_spread = finite_number(max_spread, "max_relative_spread", allow_zero=True)

    constraints = objective.get("constraints", [])
    if not isinstance(constraints, list):
        raise ValueError("objective constraints must be a list")
    for constraint in constraints:
        _require_mapping(constraint, "constraint")
        if set(constraint) != {"metric", "op", "value"}:
            raise ValueError("constraint requires metric, op and value")
        if (
            required_text(constraint["metric"], "constraint metric")
            not in _METRIC_REGISTRY
        ):
            raise ValueError(f"Unsupported constraint metric: {constraint['metric']!r}")
        if constraint["op"] not in ("<=", ">="):
            raise ValueError("constraint op must be <= or >=")
        finite_number(constraint["value"], "constraint value", allow_zero=True)

    workload = _require_mapping(value.get("workload"), "workload")
    _require_strings(
        workload,
        {
            "model_revision",
            "dataset_revision",
            "tokenizer_revision",
            "semantics_hash",
            "batch_and_sequence",
        },
        "workload",
    )
    measurement = _require_mapping(value.get("measurement"), "measurement")
    if set(measurement) != {"boundary", "warmup", "repeats", "profiler_enabled"}:
        raise ValueError("measurement requires exactly the documented fields")
    required_text(measurement["boundary"], "measurement boundary")
    nonnegative_integer(measurement["warmup"], "warmup")
    if type(measurement["repeats"]) is not int or measurement["repeats"] < 3:
        raise ValueError("repeats must be an integer of at least three")
    if measurement["profiler_enabled"] is not False:
        raise ValueError("Formal benchmark measurements must disable the profiler")

    required_constraints = {
        item["metric"] for item in constraints if item["metric"] != metric
    }
    arms = value.get("arms")
    if not isinstance(arms, list) or len(arms) != 2:
        raise ValueError("v2 requires exactly baseline and candidate arms")
    summaries = {}
    environments = {}
    fingerprints = {}
    observed_constraints = {}
    identities = set()
    for expected_id, arm in zip(("baseline", "candidate"), arms, strict=True):
        arm = _require_mapping(arm, expected_id)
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
        for field in ("code_revision", "config_hash", "environment_artifact"):
            required_text(arm[field], f"{expected_id} {field}")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", arm["config_hash"]):
            raise ValueError(f"{expected_id} config_hash must be a SHA-256 hex digest")
        identities.add((arm["code_revision"], arm["config_hash"]))
        environment = _validate_environment(arm["environment"])
        environments[expected_id] = environment
        fingerprints[expected_id] = _environment_fingerprint(environment)
        raw_metrics = _require_mapping(arm["raw_metrics"], f"{expected_id} raw_metrics")
        if set(raw_metrics) != {"unit", "samples", "constraint_metrics"}:
            raise ValueError(f"Invalid {expected_id} raw_metrics fields")
        if raw_metrics["unit"] not in units:
            raise ValueError(f"{expected_id} samples require {'/'.join(units)} units")
        summaries[expected_id] = _statistics(
            raw_metrics["samples"], expected_id, allow_zero
        )
        constraint_metrics = _require_mapping(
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
                allow_zero=_METRIC_REGISTRY[constraint_metric][1],
            )
        observed_constraints[expected_id] = constraint_metrics
        if summaries[expected_id]["count"] != measurement["repeats"]:
            raise ValueError(
                f"{expected_id} sample count must equal measurement repeats"
            )
    if len(identities) != 2:
        raise ValueError("Arms must differ in code_revision or config_hash")
    for field in _ENVIRONMENT_FIELDS:
        if environments["baseline"][field] != environments["candidate"][field]:
            raise ValueError(f"Arm environments differ in {field}")

    baseline = summaries["baseline"]["median"]
    candidate = summaries["candidate"]["median"]
    if objective["direction"] == "maximize":
        absolute_improvement = candidate - baseline
    else:
        absolute_improvement = baseline - candidate
    relative_improvement = ratio(absolute_improvement, baseline)
    constraint_results = []
    for constraint in constraints:
        values = {
            arm: summaries[arm]["median"]
            if constraint["metric"] == metric
            else observed_constraints[arm][constraint["metric"]]
            for arm in summaries
        }
        passed = all(
            observed <= constraint["value"]
            if constraint["op"] == "<="
            else observed >= constraint["value"]
            for observed in values.values()
        )
        constraint_results.append({**constraint, "passed": passed})
    spreads = {}
    for arm, summary in summaries.items():
        if summary["median"] == 0:
            spreads[arm] = 0.0 if summary["max"] == 0 else None
        else:
            spreads[arm] = (summary["max"] - summary["min"]) / summary["median"]
    noisy = max_spread is not None and any(
        spread is None or spread > max_spread for spread in spreads.values()
    )
    # A zero baseline cannot establish a positive relative threshold.
    improvement_clear = (
        minimum_improvement == 0
        if relative_improvement is None
        else relative_improvement > minimum_improvement
    )
    decision = comparison_decision(
        rejected=absolute_improvement <= 0
        or not all(item["passed"] for item in constraint_results),
        uncertain=noisy or not improvement_clear,
    )
    return {
        "version": 2,
        "task_id": value["task_id"],
        "metric": metric,
        "direction": objective["direction"],
        "baseline": summaries["baseline"],
        "candidate": summaries["candidate"],
        "environment_sha256": fingerprints,
        "relative_improvement": relative_improvement,
        "relative_spread": spreads,
        "constraints": constraint_results,
        "decision": decision,
        "decision_note": "Synthetic or structural validation is not human promotion.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python3 -m autoresearch.workflow.benchmark", description=__doc__
    )
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        result = validate(json.loads(args.report.read_text()))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Invalid benchmark: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
