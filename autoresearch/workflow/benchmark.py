"""Validate paired benchmark samples and a non-sensitive environment record."""

import argparse
from pathlib import Path
from typing import Literal, TypedDict

from autoresearch.common.decisions import comparison_decision
from autoresearch.common.json_io import print_json, read_json
from autoresearch.common.stats import (
    SampleStatistics,
    relative_delta,
    relative_spread,
    summarize_samples,
)
from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    nonnegative_integer,
    required_identifier,
    required_mapping,
    required_text,
)
from autoresearch.performance.evidence import validate_evidence

from .benchmark_arms import (
    METRIC_REGISTRY,
    EvidenceIndex,
    environment_fingerprint,
    summarize_arms,
    validate_environment,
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


class BenchmarkSummary(TypedDict):
    baseline: SampleStatistics
    candidate: SampleStatistics
    environment_sha256: str
    latency_speedup: float


def validate(
    value: BenchmarkRecord | dict, *, evidence_index: EvidenceIndex | None = None
) -> dict[str, object]:
    if (
        not isinstance(value, dict)
        or type(value.get("version")) is not int
        or value["version"] not in (1, 2)
    ):
        raise ValueError("Expected benchmark version 1 or 2")
    if value["version"] == 2:
        return _validate_v2(value, evidence_index)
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
    if value["unit"] not in METRIC_REGISTRY["latency"][0]:
        raise ValueError("Latency samples require ns/us/ms/s units")
    nonnegative_integer(value.get("warmup"), "warmup")
    environment = validate_environment(value.get("environment"))
    measurements: dict[str, SampleStatistics] = {}
    for arm in ("baseline", "candidate"):
        record = required_mapping(value.get(arm), arm)
        required_identifier(record.get("revision"), f"{arm} revision")
        measurements[arm] = summarize_samples(
            record.get("samples"), arm, allow_zero=False, minimum=2
        )
    if value["baseline"]["revision"] == value["candidate"]["revision"]:
        raise ValueError("Baseline and candidate revisions must differ")
    return {
        "baseline": measurements["baseline"],
        "candidate": measurements["candidate"],
        "environment_sha256": environment_fingerprint(environment),
        "latency_speedup": measurements["baseline"]["median"]
        / measurements["candidate"]["median"],
    }


def validate_workload(workload: object) -> None:
    fields = {
        "model_revision",
        "dataset_revision",
        "tokenizer_revision",
        "semantics_hash",
        "batch_and_sequence",
    }
    mapping = exact_fields(workload, fields, "workload")
    for field in sorted(fields):
        required_text(mapping[field], f"workload {field}")


def _reject_unknown(mapping: dict, allowed: set[str], label: str) -> None:
    extra = set(mapping) - allowed
    if extra:
        raise ValueError(f"Unknown {label} fields: {sorted(map(str, extra))}")


def validate_settings(value: dict) -> tuple[float, float | None]:
    """Validate the parts of a Benchmark v2 contract fixed before collecting samples."""
    required_text(value.get("task_id"), "task_id")
    objective = required_mapping(value.get("objective"), "objective")
    _reject_unknown(
        objective, {"metric", "direction", "constraints", "acceptance"}, "objective"
    )
    metric = required_text(objective.get("metric"), "objective metric")
    if metric not in METRIC_REGISTRY:
        raise ValueError(f"Unsupported objective metric: {metric!r}")
    if objective.get("direction") not in ("maximize", "minimize"):
        raise ValueError("objective direction must be maximize or minimize")
    acceptance = required_mapping(
        objective.get("acceptance", {}), "objective acceptance"
    )
    _reject_unknown(
        acceptance,
        {"minimum_relative_improvement", "max_relative_spread"},
        "objective acceptance",
    )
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
        required_mapping(constraint, "constraint")
        if set(constraint) != {"metric", "op", "value"}:
            raise ValueError("constraint requires metric, op and value")
        if (
            required_text(constraint["metric"], "constraint metric")
            not in METRIC_REGISTRY
        ):
            raise ValueError(f"Unsupported constraint metric: {constraint['metric']!r}")
        if constraint["op"] not in ("<=", ">="):
            raise ValueError("constraint op must be <= or >=")
        finite_number(constraint["value"], "constraint value", allow_zero=True)

    validate_workload(value.get("workload"))
    measurement = required_mapping(value.get("measurement"), "measurement")
    fields = {"boundary", "warmup", "repeats", "profiler_enabled"}
    if "evidence" in measurement:
        fields.add("evidence")
    if set(measurement) != fields:
        raise ValueError("measurement requires exactly the documented fields")
    required_text(measurement["boundary"], "measurement boundary")
    nonnegative_integer(measurement["warmup"], "warmup")
    if type(measurement["repeats"]) is not int or measurement["repeats"] < 3:
        raise ValueError("repeats must be an integer of at least three")
    if measurement["profiler_enabled"] is not False:
        raise ValueError("Formal benchmark measurements must disable the profiler")

    if metric == "accepted_samples_per_second" and "evidence" not in measurement:
        raise ValueError("RL acceptance requires raw iteration evidence")
    if "evidence" in measurement:
        unit = validate_evidence(measurement, objective)
        if "unit" in value and value["unit"] != unit:
            raise ValueError(f"Planned evidence requires {unit} units")
    return minimum_improvement, max_spread


def _validate_v2(
    value: dict, evidence_index: EvidenceIndex | None
) -> dict[str, object]:
    _reject_unknown(
        value,
        {"version", "task_id", "objective", "workload", "measurement", "arms"},
        "Benchmark v2",
    )
    minimum_improvement, max_spread = validate_settings(value)
    objective = value["objective"]
    metric = objective["metric"]
    constraints = objective.get("constraints", [])
    measurement = value["measurement"]
    summaries, observed_constraints, fingerprints, receipts = summarize_arms(
        value.get("arms"),
        metric,
        constraints,
        measurement,
        evidence_index=evidence_index,
    )
    baseline = summaries["baseline"]["median"]
    candidate = summaries["candidate"]["median"]
    better, worse = (
        (candidate, baseline)
        if objective["direction"] == "maximize"
        else (baseline, candidate)
    )
    relative_improvement = relative_delta(better, worse, baseline)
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
    spreads = {arm: relative_spread(summary) for arm, summary in summaries.items()}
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
        rejected=better <= worse
        or any(row["blocked_by"] for arm in receipts.values() for row in arm)
        or not all(item["passed"] for item in constraint_results),
        uncertain=noisy or not improvement_clear,
    )
    return {
        "version": 2,
        **({"evidence": receipts} if receipts else {}),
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
    parser.add_argument(
        "--profile",
        action="append",
        type=Path,
        metavar="BINDING",
        help="Attach independently verified diagnostic traces after scoring (one per arm)",
    )
    parser.add_argument(
        "--microbenchmark",
        type=Path,
        metavar="BINDING",
        help="Attach a paired BF16 GEMM review after scoring the caller",
    )
    args = parser.parse_args()
    try:
        record = read_json(args.report)
        result = validate(record)
        if args.profile:
            from .profile_review import review_profiles

            result["profiles"] = review_profiles(record, result, args.profile)
        if args.microbenchmark:
            from .microbenchmark_review import review_microbenchmark

            result["microbenchmark"] = review_microbenchmark(
                record, result, args.microbenchmark
            )
        print_json(result)
    except (OSError, ValueError, OverflowError, EOFError) as error:
        parser.exit(1, f"Invalid benchmark: {error}\n")


if __name__ == "__main__":
    main()
