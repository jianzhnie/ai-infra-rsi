# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Graph-replay microbenchmark with rotating weight buffers (CUDA and ROCm).

Platform-agnostic: HIP implements the torch.cuda.* API, including CUDAGraph.
Pattern: capture one graph (HIP graph on ROCm) containing R*INNER calls
cycling over R rotating weight buffers, then time replays with CUDA/HIP
events. Rotation reduces repeated weight reuse. Verify the cache behavior on
the target device. See the kernel-microbenchmark Skill for measurement guidance.
"""

import torch

from autoresearch.common.validation import nonnegative_integer

from .single_gpu import run_cases

LLC_TARGET_BYTES = 400 * 1024**2  # above 256 MB MI355X LLC and B200 L2 (126 MB)
INNER = 2  # repeat slots within one graph to amortize per-replay overhead
REPLAYS = 10  # replays per round: makes each measurement large vs overhead
ROUNDS = 5  # median across rounds: replay time is not always stable
WARMUP = 5  # warmup replays to reach steady clocks before timing


def graph_samples_ms(calls, inner=INNER, replays=REPLAYS, rounds=ROUNDS) -> list[float]:
    """Return the mean milliseconds per call for each timed replay round."""
    if not calls:
        raise ValueError("At least one graph call is required")
    for label, count in (("inner", inner), ("replays", replays), ("rounds", rounds)):
        nonnegative_integer(count, label, positive=True)
    for call in calls:
        call()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):  # capture runs on a side stream
        for _ in range(inner):
            for call in calls:
                call()
    torch.accelerator.synchronize()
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
    torch.accelerator.synchronize()
    return [s.elapsed_time(e) / (replays * len(calls) * inner) for s, e in events]


def main() -> None:
    if not torch.accelerator.is_available():
        raise RuntimeError("No GPU visible (torch.accelerator covers HIP on ROCm).")

    run_cases(graph_samples_ms, rotation_bytes=LLC_TARGET_BYTES)


if __name__ == "__main__":
    main()
