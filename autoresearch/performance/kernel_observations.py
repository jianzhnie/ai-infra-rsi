"""Reduce paired caller observations without trusting declared error maxima."""

from autoresearch.common.json_io import json_fingerprint
from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    finite_value,
    require_list_size,
    required_text,
)

FIELDS = {
    "actual_implementation",
    "baseline_ms",
    "candidate_ms",
    "reference",
    "baseline_output",
    "candidate_output",
}


def _max_error(values, reference: list, label: str) -> float:
    if not isinstance(values, list) or len(values) != len(reference):
        raise ValueError(f"{label} length differs from reference")
    maximum = 0
    for value, expected in zip(values, reference, strict=True):
        finite_value(value, label)
        maximum = max(maximum, abs(value - expected))
    finite_number(maximum, "absolute error", allow_zero=True)
    return maximum


def reduce_observations(case: dict, implementation: str, repeats: int) -> dict:
    """Retain any wrong dispatch, then unknown dispatch, ahead of a good run."""
    rows = case["observations"]
    if not isinstance(rows, list) or len(rows) != repeats:
        raise ValueError("Kernel observation count must match measurement repeats")
    actual = implementation
    samples = {"baseline": [], "candidate": []}
    errors = {"baseline": 0, "candidate": 0}
    size = None
    for row in rows:
        exact_fields(row, FIELDS, "kernel observation")
        path = row["actual_implementation"]
        if path is None:
            if actual == implementation:
                actual = None
        elif required_text(path, "actual_implementation") != implementation:
            actual = path
        reference = row["reference"]
        require_list_size(reference, "reference", 1)
        if size is not None and len(reference) != size:
            raise ValueError("Reference length changed within a kernel case")
        size = len(reference)
        for value in reference:
            finite_value(value, "reference")
        for arm in samples:
            samples[arm].append(finite_number(row[arm + "_ms"], arm + "_ms"))
            field = arm + "_output"
            errors[arm] = max(errors[arm], _max_error(row[field], reference, field))
    return {
        "artifact_id": case["artifact_id"],
        "reference_id": case["reference_id"],
        "case_sha256": json_fingerprint(case),
        "actual_implementation": actual,
        "max_abs_error": max(errors.values()),
        "baseline_max_abs_error": errors["baseline"],
        "candidate_max_abs_error": errors["candidate"],
        "baseline_samples": samples["baseline"],
        "candidate_samples": samples["candidate"],
    }
