# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-device BF16 workloads shared by CUPTI and graph replay."""

from collections.abc import Callable
from functools import partial

import pandas as pd
import torch

from .gemm import bf16_row, median_latency_us

Timer = Callable[[list[Callable[[], torch.Tensor]]], list[float]]

MATMUL_CASES = (
    ("compute-bound", "compute-bound", 4096, 4096, 4096),
    ("small-M", "decode-GEMM", 16, 16384, 8192),
)


def run_cases(timer: Timer, *, rotation_bytes: int | None = None) -> None:
    """Pass checked calls to a timer returning milliseconds per call."""
    torch.set_default_device("cuda")
    torch.manual_seed(0)
    rows = []
    for name, replay_name, m, n, k in MATMUL_CASES:
        slots = 1
        if rotation_bytes is not None:
            weight_bytes = k * n * 2
            slots = max(2, -(-rotation_bytes // weight_bytes))
            name = replay_name
        samples = _measure(timer, m, n, k, slots)
        us = median_latency_us(samples)
        rows.append(
            bf16_row(
                name, m, n, k, us, slots=slots if rotation_bytes is not None else None
            )
        )
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def _measure(timer: Timer, m: int, n: int, k: int, slots: int) -> list[float]:
    # Keep all weights alive through capture/replay, then release before the next shape.
    a = torch.randn(m, k, dtype=torch.bfloat16)
    out = torch.empty(m, n, dtype=torch.bfloat16)
    calls = []
    for _ in range(slots):
        weight = torch.randn(k, n, dtype=torch.bfloat16)
        call = partial(torch.mm, a, weight, out=out)
        call()
        ref = torch.mm(a, weight)
        torch.accelerator.synchronize()
        torch.testing.assert_close(out, ref, atol=1e-1, rtol=1e-1)
        del ref
        calls.append(call)
    return timer(calls)
