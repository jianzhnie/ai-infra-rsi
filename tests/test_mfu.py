"""MFU/HFU calculations use explicit model and hardware accounting."""

import pytest

from autoresearch.performance.training import compute_utilization


def ledger():
    return {
        "effective_tokens": 1000,
        "wall_seconds": 2,
        "theoretical_model_flops": 6_000_000_000,
        "actual_executed_flops": 6_000_000_000,
        "device_peak_flops_per_second": [3_000_000_000, 3_000_000_000],
        "peak_source": "synthetic device peaks; not hardware measurements",
    }


def test_dense_ledger_computes_mfu_and_device_throughput() -> None:
    result = compute_utilization(ledger())
    assert result["mfu"] == 0.5
    assert result["hfu"] == 0.5
    assert result["effective_tokens_per_second"] == 500
    assert result["effective_tokens_per_second_per_device"] == 250
    assert result["theoretical_flops_per_effective_token"] == 6_000_000


def test_moe_or_long_sequence_ledger_can_leave_hfu_unknown() -> None:
    record = ledger()
    record["theoretical_model_flops"] = 9_000_000_000
    record["actual_executed_flops"] = None
    result = compute_utilization(record)
    assert result["mfu"] == 0.75
    assert result["hfu"] is None
    assert result["hfu_status"] == "unknown_actual_flops_not_measured"


def test_recompute_affects_hfu_not_theoretical_mfu() -> None:
    record = ledger()
    record["actual_executed_flops"] = 8_000_000_000
    result = compute_utilization(record)
    assert result["mfu"] == 0.5
    assert result["hfu"] == pytest.approx(2 / 3)


def test_inconsistent_actual_flops_are_rejected() -> None:
    record = ledger()
    record["actual_executed_flops"] = 5_000_000_000
    with pytest.raises(ValueError, match="cannot be below"):
        compute_utilization(record)


@pytest.mark.parametrize(
    "field", ["effective_tokens", "wall_seconds", "theoretical_model_flops"]
)
def test_invalid_measurements_are_rejected(field: str) -> None:
    record = ledger()
    record[field] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        compute_utilization(record)


@pytest.mark.parametrize(
    "change",
    [
        {"effective_tokens": 12.5},
        {"actual_executed_flops": 2**53, "theoretical_model_flops": 2**53 + 1},
        {"wall_seconds": 1e-240, "device_peak_flops_per_second": [1e-240]},
        {"wall_seconds": 1e300},
    ],
)
def test_impossible_work_or_capacity_is_rejected(change):
    with pytest.raises(ValueError):
        compute_utilization(ledger() | change)
