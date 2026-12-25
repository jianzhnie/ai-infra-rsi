"""Check per-shape caller regressions independently of aggregate latency."""

from autoresearch.common.decisions import comparison_decision
from autoresearch.common.stats import relative_delta, relative_spread, summarize_samples
from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    required_text,
    unique_records,
)
from autoresearch.performance.kernel_observations import reduce_observations


def validate_cases(cases: list) -> dict:
    limits = {}
    fields = {"case_id", "reference_id", "max_abs_error", "max_relative_regression"}
    for case in unique_records(cases, fields, "kernel case", "case_id"):
        required_text(case["reference_id"], "reference_id")
        for key in ("max_abs_error", "max_relative_regression"):
            finite_number(case[key], key, allow_zero=True)
        limits[case["case_id"]] = case
    return limits


def _review_case(case, limit, implementation, repeats, max_spread):
    if case["reference_id"] != limit["reference_id"]:
        raise ValueError("Kernel reference differs from plan")
    actual = case["actual_implementation"]
    if actual is not None:
        required_text(actual, "actual_implementation")
    error = finite_number(case["max_abs_error"], "max_abs_error", allow_zero=True)
    baseline = summarize_samples(case["baseline_samples"], "baseline", allow_zero=False)
    candidate = summarize_samples(
        case["candidate_samples"], "candidate", allow_zero=False
    )
    if baseline["count"] != repeats or candidate["count"] != repeats:
        raise ValueError("Kernel case sample count must match measurement repeats")
    regression = relative_delta(
        candidate["median"], baseline["median"], baseline["median"]
    )
    spread = max(relative_spread(baseline), relative_spread(candidate))
    failed = []
    if actual is not None and actual != implementation:
        failed.append("dispatch")
    if error > limit["max_abs_error"]:
        failed.append("numerics")
    if regression > limit["max_relative_regression"]:
        failed.append("caller_regression")
    return {
        "artifact_id": required_text(case["artifact_id"], "kernel artifact_id"),
        "actual_implementation": actual,
        "max_abs_error": error,
        "relative_regression": regression,
        "max_observed_spread": spread,
        "failures": failed,
        "decision": comparison_decision(
            rejected=bool(failed), uncertain=actual is None or spread > max_spread
        ),
    }


def review_kernel(kernel: dict, limits: dict, benchmark: dict) -> dict:
    exact_fields(kernel, {"implementation", "boundary", "unit", "cases"}, "kernel")
    objective = benchmark["objective"]
    measurement = benchmark["measurement"]
    if objective["metric"] != "latency":
        raise ValueError("Kernel cases require caller latency")
    if (
        kernel["boundary"] != measurement["boundary"]
        or kernel["unit"] != benchmark["arms"][0]["raw_metrics"]["unit"]
    ):
        raise ValueError("Kernel case boundary and unit must match caller")
    max_spread = objective.get("acceptance", {}).get("max_relative_spread")
    if max_spread is None:
        raise ValueError("Kernel cases require max_relative_spread")
    implementation = required_text(kernel["implementation"], "implementation")
    cases = {}
    raw = "evidence" in measurement
    fields = {"case_id", "reference_id", "artifact_id"}
    if raw:
        fields.add("observations")
    else:
        fields.update(
            {
                "actual_implementation",
                "max_abs_error",
                "baseline_samples",
                "candidate_samples",
            }
        )
    rows = kernel["cases"]
    # A missing shape prevents confirmation, but its search still consumed resources.
    if not isinstance(rows, list):
        raise ValueError("Kernel observations must be a list")
    if rows:
        for case in unique_records(rows, fields, "kernel observation", "case_id"):
            key = case["case_id"]
            if key not in limits:
                raise ValueError(f"Unplanned kernel case {key}")
            if raw:
                case = reduce_observations(case, implementation, measurement["repeats"])
            cases[key] = _review_case(
                case, limits[key], implementation, measurement["repeats"], max_spread
            )
            if raw:
                for field in (
                    "case_sha256",
                    "baseline_max_abs_error",
                    "candidate_max_abs_error",
                ):
                    cases[key][field] = case[field]
    missing = [key for key in limits if key not in cases]
    decisions = [case["decision"] for case in cases.values()]
    return {
        "implementation": implementation,
        "cases": cases,
        "missing": missing,
        "decision": comparison_decision(
            rejected="rejected" in decisions,
            uncertain=bool(missing) or "inconclusive" in decisions,
        ),
    }
