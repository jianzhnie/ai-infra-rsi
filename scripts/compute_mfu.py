"""Compute model MFU/HFU from an explicit FLOPs ledger and measured window."""

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from autoresearch.performance.numbers import finite_number
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autoresearch.performance.numbers import finite_number

INPUT_FIELDS = {
    "effective_tokens",
    "wall_seconds",
    "theoretical_model_flops",
    "actual_executed_flops",
    "device_peak_flops_per_second",
    "peak_source",
}


def compute_utilization(record: dict) -> dict:
    if not isinstance(record, dict) or set(record) != INPUT_FIELDS:
        raise ValueError("MFU input has missing or unknown fields")
    tokens = finite_number(record["effective_tokens"], "effective_tokens")
    wall_seconds = finite_number(record["wall_seconds"], "wall_seconds")
    theoretical = finite_number(
        record["theoretical_model_flops"], "theoretical_model_flops"
    )
    peaks = record["device_peak_flops_per_second"]
    if not isinstance(peaks, list) or not peaks:
        raise ValueError("device_peak_flops_per_second must be a nonempty list")
    peak_values = [
        finite_number(peak, f"device peak {index}") for index, peak in enumerate(peaks)
    ]
    if not isinstance(record["peak_source"], str) or not record["peak_source"].strip():
        raise ValueError("peak_source is required")
    peak_total = sum(peak_values)
    actual = record["actual_executed_flops"]
    if actual is None:
        hfu = None
        hfu_status = "unknown_actual_flops_not_measured"
    else:
        actual = finite_number(actual, "actual_executed_flops")
        if actual < theoretical:
            raise ValueError(
                "actual_executed_flops cannot be below theoretical model FLOPs"
            )
        hfu = actual / (wall_seconds * peak_total)
        hfu_status = "measured"
    return {
        "device_count": len(peak_values),
        "effective_tokens": tokens,
        "wall_seconds": wall_seconds,
        "effective_tokens_per_second": tokens / wall_seconds,
        "effective_tokens_per_second_per_device": tokens
        / wall_seconds
        / len(peak_values),
        "theoretical_flops_per_effective_token": theoretical / tokens,
        "mfu": theoretical / (wall_seconds * peak_total),
        "hfu": hfu,
        "hfu_status": hfu_status,
        "peak_flops_per_second_total": peak_total,
        "peak_source": record["peak_source"],
        "accounting": "theoretical_excludes_recompute;actual_includes_recompute",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    args = parser.parse_args()
    try:
        result = compute_utilization(json.loads(args.ledger.read_text()))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Invalid MFU ledger: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
