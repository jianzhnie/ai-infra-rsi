# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""FlashInfer CUPTI microbenchmark template with throughput metrics."""

import torch
from flashinfer.testing import bench_gpu_time_with_cupti

from .single_gpu import run_cases

WARMUP = 25


def cupti_samples_ms(calls) -> list[float]:
    (run,) = calls
    for _ in range(WARMUP):
        run()
    torch.accelerator.synchronize()
    return [float(ms) for ms in bench_gpu_time_with_cupti(run)]


def main() -> None:
    if not torch.accelerator.is_available() or torch.version.cuda is None:
        raise RuntimeError("CUDA is required for CUPTI kernel timing.")

    run_cases(cupti_samples_ms)


if __name__ == "__main__":
    main()
