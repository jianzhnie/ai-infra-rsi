# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""FlashInfer CUPTI microbenchmark template with throughput metrics."""

import argparse

from .recording import add_output
from .single_gpu import run_cases

WARMUP = 25


def cupti_samples_ms(calls) -> list[float]:
    import torch
    from flashinfer.testing import bench_gpu_time_with_cupti

    (run,) = calls
    for _ in range(WARMUP):
        run()
    torch.cuda.synchronize()
    return [float(ms) for ms in bench_gpu_time_with_cupti(run)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_output(parser)
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("CUDA is required for CUPTI kernel timing.")

    run_cases(cupti_samples_ms, warmup=WARMUP, output=args.output)


if __name__ == "__main__":
    main()
