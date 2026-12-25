# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Graph-replay microbenchmark with rotating weight buffers (CUDA and ROCm).

Platform-agnostic: HIP implements the torch.cuda.* API, including CUDAGraph.
Pattern: capture one graph (HIP graph on ROCm) containing R*INNER calls
cycling over R rotating weight buffers, then time replays with CUDA/HIP
events. Rotation reduces repeated weight reuse. Verify the cache behavior on
the target device. See the kernel-microbenchmark Skill for measurement guidance.
"""

import argparse
from functools import partial

from autoresearch.common.validation import nonnegative_integer

from .recording import add_output
from .single_gpu import run_cases

LLC_TARGET_BYTES = 400 * 1024**2  # above 256 MB MI355X LLC and B200 L2 (126 MB)
INNER = 2  # repeat slots within one graph to amortize per-replay overhead
REPLAYS = 10  # replays per round: makes each measurement large vs overhead
ROUNDS = 5  # median across rounds: replay time is not always stable
WARMUP = 5  # warmup replays to reach steady clocks before timing


def graph_elapsed_ms(
    calls, inner=INNER, replays=REPLAYS, rounds=ROUNDS, *, prepared=False
):
    """Raw event intervals before dividing by calls in each round."""
    if not calls:
        raise ValueError("At least one graph call is required")
    for label, count in (("inner", inner), ("replays", replays), ("rounds", rounds)):
        nonnegative_integer(count, label, positive=True)
    import torch

    if not prepared:
        for call in calls:
            call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):  # capture runs on a side stream
        for _ in range(inner):
            for call in calls:
                call()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(rounds)]
    for _ in range(WARMUP):
        graph.replay()
    # No sync between warmup and the first round: queued replays keep the GPU
    # busy, so each round's launch latency stays outside its event window.
    for s, e in events:
        s.record()
        for _ in range(replays):
            graph.replay()
        e.record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) for s, e in events]


def graph_samples_ms(calls, inner=INNER, replays=REPLAYS, rounds=ROUNDS) -> list[float]:
    """Preserve the per-call milliseconds API used by custom workloads."""
    intervals = graph_elapsed_ms(calls, inner, replays, rounds)
    return [value / (replays * len(calls) * inner) for value in intervals]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_output(parser)
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA or HIP device is required.")
    run_cases(
        partial(graph_elapsed_ms, prepared=True),
        rotation_bytes=LLC_TARGET_BYTES,
        warmup=WARMUP,
        output=args.output,
        inner=INNER,
        replays=REPLAYS,
    )


if __name__ == "__main__":
    main()
