"""Validate paired benchmark samples and a non-sensitive environment record."""

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Literal, TypedDict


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
        isinstance(value, dict)
        and type(value.get("version")) is int
        and value["version"] == 2
    ):
        return _validate_v2(value)
    if (
        not isinstance(value, dict)
        or type(value.get("version")) is not int
        or value["version"] != 1
    ):
        raise ValueError("Expected benchmark version 1 or 2")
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
        if not isinstance(value.get(field), str) or not value[field].strip():
            raise ValueError(f"Missing {field}")
    if value["metric"] != "latency":
        raise ValueError("This format currently supports latency only")
    if value["unit"] not in ("ns", "us", "ms", "s"):
        raise ValueError("Latency samples require ns/us/ms/s units")
    if type(value.get("warmup")) is not int or value["warmup"] < 0:
        raise ValueError("warmup must be a nonnegative integer")
    environment = value.get("environment")
    fields = {
        "device",
        "device_count",
        "topology",
        "driver",
        "runtime",
        "compiler",
        "framework",
    }
    if not isinstance(environment, dict) or set(environment) != fields:
        raise ValueError("Environment requires exactly the documented fields")
    for key in fields - {"device_count"}:
        if not isinstance(environment[key], str) or not environment[key].strip():
            raise ValueError(f"Missing environment {key}")
    if type(environment["device_count"]) is not int or environment["device_count"] < 1:
        raise ValueError("device_count must be positive")
    measurements: dict[str, SampleStatistics] = {}
    for arm in ("baseline", "candidate"):
        record = value.get(arm)
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("revision"), str)
            or not record["revision"].strip()
        ):
            raise ValueError(f"Missing {arm} revision")
        samples = record.get("samples")
        if not isinstance(samples, list) or len(samples) < 2:
            raise ValueError(f"{arm} requires repeated samples")
        if any(
            type(x) not in (int, float) or not math.isfinite(x) or x <= 0
            for x in samples
        ):
            raise ValueError("Samples must be finite positive numbers")
        measurements[arm] = {
            "median": statistics.median(samples),
            "min": min(samples),
            "max": max(samples),
            "count": len(samples),
        }
    if value["baseline"]["revision"] == value["candidate"]["revision"]:
        raise ValueError("Baseline and candidate revisions must differ")
    encoded = json.dumps(
        environment, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return {
        "baseline": measurements["baseline"],
        "candidate": measurements["candidate"],
        "environment_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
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


def _require_strings(value: dict, fields: set[str], label: str) -> None:
    if set(value) != fields:
        raise ValueError(f"{label} requires exactly the documented fields")
    for field in fields:
        if not isinstance(value[field], str) or not value[field].strip():
            raise ValueError(f"Missing {label} {field}")


def _finite_number(value, label: str, *, allow_zero: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    if value < 0 or (value == 0 and not allow_zero):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{label} must be {qualifier}")
    return float(value)


def _statistics(samples: list, label: str, allow_zero: bool) -> SampleStatistics:
    if not isinstance(samples, list) or len(samples) < 3:
        raise ValueError(f"{label} requires at least three samples")
    for sample in samples:
        _finite_number(sample, f"{label} sample", allow_zero=allow_zero)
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
    if not isinstance(value.get("task_id"), str) or not value["task_id"].strip():
        raise ValueError("Missing task_id")
    objective = _require_mapping(value.get("objective"), "objective")
    metric = objective.get("metric")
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
    minimum_improvement = _finite_number(
        acceptance.get("minimum_relative_improvement", 0),
        "minimum_relative_improvement",
        allow_zero=True,
    )
    max_spread = acceptance.get("max_relative_spread")
    if max_spread is not None:
        max_spread = _finite_number(max_spread, "max_relative_spread", allow_zero=True)

    constraints = objective.get("constraints", [])
    if not isinstance(constraints, list):
        raise ValueError("objective constraints must be a list")
    for constraint in constraints:
        _require_mapping(constraint, "constraint")
        if set(constraint) != {"metric", "op", "value"}:
            raise ValueError("constraint requires metric, op and value")
        if constraint["metric"] not in _METRIC_REGISTRY:
            raise ValueError(f"Unsupported constraint metric: {constraint['metric']!r}")
        if constraint["op"] not in ("<=", ">="):
            raise ValueError("constraint op must be <= or >=")
        _finite_number(constraint["value"], "constraint value", allow_zero=True)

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
    if (
        not isinstance(measurement["boundary"], str)
        or not measurement["boundary"].strip()
    ):
        raise ValueError("Missing measurement boundary")
    if type(measurement["warmup"]) is not int or measurement["warmup"] < 0:
        raise ValueError("warmup must be a nonnegative integer")
    if type(measurement["repeats"]) is not int or measurement["repeats"] < 3:
        raise ValueError("repeats must be an integer of at least three")
    if measurement["profiler_enabled"] is not False:
        raise ValueError("Formal benchmark measurements must disable the profiler")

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
            if not isinstance(arm[field], str) or not arm[field].strip():
                raise ValueError(f"Missing {expected_id} {field}")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", arm["config_hash"]):
            raise ValueError(f"{expected_id} config_hash must be a SHA-256 hex digest")
        identities.add((arm["code_revision"], arm["config_hash"]))
        environment = _require_mapping(arm["environment"], f"{expected_id} environment")
        if set(environment) != _ENVIRONMENT_FIELDS:
            raise ValueError("Environment requires exactly the documented fields")
        for field in _ENVIRONMENT_FIELDS - {"device_count"}:
            if (
                not isinstance(environment[field], str)
                or not environment[field].strip()
            ):
                raise ValueError(f"Missing environment {field}")
        if (
            type(environment["device_count"]) is not int
            or environment["device_count"] < 1
        ):
            raise ValueError("device_count must be positive")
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
        required_constraints = {
            item["metric"] for item in constraints if item["metric"] != metric
        }
        if set(constraint_metrics) != required_constraints:
            raise ValueError(
                f"{expected_id} constraint_metrics do not match constraints"
            )
        for constraint_metric, observed in constraint_metrics.items():
            _finite_number(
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
    relative_improvement = absolute_improvement / baseline if baseline != 0 else None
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
    improvement_clear = absolute_improvement > 0 and (
        relative_improvement is None
        and minimum_improvement == 0
        or relative_improvement is not None
        and relative_improvement > minimum_improvement
    )
    if (
        not all(item["passed"] for item in constraint_results)
        or absolute_improvement <= 0
    ):
        decision = "rejected"
    elif noisy or not improvement_clear:
        decision = "inconclusive"
    else:
        decision = "accepted"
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        result = validate(json.loads(args.report.read_text()))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Invalid benchmark: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
