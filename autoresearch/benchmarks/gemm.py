# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GEMM measurement units and theoretical work, independent of GPU libraries."""

from autoresearch.common.stats import summarize_samples
from autoresearch.common.validation import (
    finite_number,
    nonnegative_integer,
    required_text,
)


def median_latency_us(samples_ms: list[float]) -> float:
    """Device events and CUPTI report milliseconds. Tables use microseconds."""
    summary = summarize_samples(samples_ms, "latency_ms", allow_zero=False, minimum=1)
    return finite_number(summary["median"] * 1000.0, "latency_us")


def gemm_tflops(m: int, n: int, k: int, us: float) -> float:
    """Count one multiply and add per element of the logical reduction."""
    for label, size in (("m", m), ("n", n), ("k", k)):
        nonnegative_integer(size, label, positive=True)
    rate = 2 * m * n * k / (finite_number(us, "latency_us") * 1e6)
    return finite_number(rate, "TFLOP/s")


def bf16_row(
    name: str, m: int, n: int, k: int, us: float, *, slots: int | None = None
) -> dict:
    """Estimate bytes for one read of each BF16 input and one output write."""
    required_text(name, "case")
    row = {"case": name, "shape": f"{m}x{n}x{k}"}
    if slots is not None:
        row["slots"] = nonnegative_integer(slots, "slots", positive=True)
    return {
        **row,
        "us": us,
        "tflops": gemm_tflops(m, n, k, us),
        "gbps": finite_number(2 * (m * k + k * n + m * n) / (us * 1e3), "GB/s"),
    }
