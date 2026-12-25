# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Minimal multi-GPU GEMM + reduce-scatter microbenchmark.

Run on one node with, for example:

    torchrun --standalone --nproc-per-node=8 \
        --module autoresearch.benchmarks.multi_gpu_gemm_rs
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

from .evidence import FORMAT, summarize, validate_slots
from .recording import add_output, environment, save_record, witness

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[4096],
        help="Per-rank K values",
    )
    parser.add_argument("--num-workspaces", type=int, default=10)
    parser.add_argument("--warmup-replays", type=int, default=5)
    parser.add_argument("--samples", type=int, default=20)
    add_output(parser)
    args = parser.parse_args()
    if (
        min(*args.m, *args.k, args.n, args.num_workspaces, args.samples) <= 0
        or args.warmup_replays < 0
    ):
        parser.error(
            "Dimensions, workspaces and samples must be positive and warmup nonnegative"
        )
    if len(set(args.m)) != len(args.m) or len(set(args.k)) != len(args.k):
        parser.error("Duplicate GEMM shapes")
    return args


def make_gemm_rs(
    x: torch.Tensor,
    weight: torch.Tensor,
    partial: torch.Tensor,
    output: torch.Tensor,
    rows: int,
    device_group: dist.ProcessGroup,
) -> Callable[[], None]:
    import torch
    import torch.distributed as dist

    def run() -> None:
        torch.mm(x, weight.T, out=partial[:rows])
        dist.reduce_scatter_single(output, partial, group=device_group)

    return run


def _gather(value, cpu_group):
    import torch.distributed as dist

    workers = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(workers, value, group=cpu_group)
    return workers


def check_correctness(
    graphs, outputs, inputs, weights, padded_m, rank, device_group, cpu_group, timer
):
    """Check each captured workspace. All ranks see the same failures before timing."""
    import torch
    import torch.distributed as dist

    m, n = inputs[0].shape[0], weights[0].shape[0]
    rows = padded_m // dist.get_world_size(device_group)
    valid = min(rows, max(0, m - rank * rows))
    checks = {name: [] for name in graphs}
    for slot, (x, weight) in enumerate(zip(inputs, weights, strict=True)):
        expected = torch.zeros((padded_m, n), device=x.device, dtype=torch.float32)
        torch.mm(x.float(), weight.T.float(), out=expected[:m])
        dist.all_reduce(expected, group=device_group)
        ref = expected[rank * rows : (rank + 1) * rows]
        for name, bundles in graphs.items():
            output = outputs[name]
            output.fill_(float("nan"))
            bundles[slot].replay()
            checks[name].append(witness(output, ref, slot, "gemm_rs", valid))
    workers = _gather(checks, cpu_group)
    for worker, data in enumerate(workers):
        for name in graphs:
            validate_slots(data[name], timer, worker, rows, m, n)
    return workers


def capture_graph(
    run: Callable[[], None],
    cpu_group: dist.ProcessGroup,
) -> tuple[torch.cuda.CUDAGraph, torch.cuda.Stream]:
    import torch
    import torch.distributed as dist

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    dist.barrier(group=cpu_group)
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    stream.synchronize()
    dist.barrier(group=cpu_group)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    dist.barrier(group=cpu_group)
    return graph, stream


def benchmark_graphs(
    candidate_graphs: dict[str, list[torch.cuda.CUDAGraph]],
    warmup_replays: int,
    samples: int,
    device_barrier: Callable[[], None],
) -> dict[str, list[float]]:
    import torch

    candidate_names = list(candidate_graphs)

    def replay_order(round_index: int):
        # Warmup and measurement must issue collectives in the same rank order.
        for offset in range(len(candidate_names)):
            name = candidate_names[(round_index + offset) % len(candidate_names)]
            graphs = candidate_graphs[name]
            yield name, graphs[round_index % len(graphs)]

    for round_index in range(warmup_replays):
        for _, graph in replay_order(round_index):
            device_barrier()
            graph.replay()
    torch.cuda.synchronize()

    timings: dict[str, list[float]] = {name: [] for name in candidate_names}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for sample_index in range(samples):
        for name, graph in replay_order(sample_index):
            device_barrier()
            start.record()
            graph.replay()
            end.record()
            end.synchronize()

            timings[name].append(start.elapsed_time(end))
    return timings


def benchmark_shape(
    m: int,
    n: int,
    k: int,
    num_workspaces: int,
    warmup_replays: int,
    samples: int,
    device: torch.device,
    rank: int,
    world_size: int,
    device_group: dist.ProcessGroup,
    cpu_group: dist.ProcessGroup,
    device_barrier: Callable[[], None],
) -> dict:
    import torch
    import torch.distributed._symmetric_memory as symm_mem

    padded_m = (m + world_size - 1) // world_size * world_size
    local_m = padded_m // world_size

    seed = 1000 + m + k
    generator = torch.Generator(device=device).manual_seed(seed + rank * 10)
    inputs = []
    weights = []
    for _ in range(num_workspaces):
        inputs.append(
            torch.randn(m, k, dtype=torch.bfloat16, device=device, generator=generator)
        )
        weights.append(
            torch.randn(n, k, dtype=torch.bfloat16, device=device, generator=generator)
        )

    ring_partial = torch.empty(padded_m, n, dtype=torch.bfloat16, device=device)
    ldmc_partial = symm_mem.empty(
        (padded_m, n),
        dtype=torch.bfloat16,
        device=device,
    )
    ldmc_handle = symm_mem.rendezvous(ldmc_partial, device_group)
    ring_output = torch.empty(local_m, n, dtype=torch.bfloat16, device=device)
    ldmc_output = torch.empty_like(ring_output)
    if padded_m > m:
        ring_partial[m:].zero_()
        ldmc_partial[m:].zero_()

    candidate_runs = {
        "standard": [
            make_gemm_rs(
                x,
                weight,
                ring_partial,
                ring_output,
                m,
                device_group,
            )
            for x, weight in zip(inputs, weights, strict=True)
        ],
        "symmetric": [
            make_gemm_rs(
                x,
                weight,
                ldmc_partial,
                ldmc_output,
                m,
                device_group,
            )
            for x, weight in zip(inputs, weights, strict=True)
        ],
    }
    candidate_graphs = {}
    graph_keepalive: list[object] = [ldmc_handle]
    for name, runs in candidate_runs.items():
        bundles = [capture_graph(run, cpu_group) for run in runs]
        candidate_graphs[name] = [graph for graph, _ in bundles]
        graph_keepalive.extend(bundles)

    timer = {
        "method": "gemm_rs",
        "warmup": warmup_replays,
        "slots": num_workspaces,
        "rounds": samples,
        "inner": 1,
        "replays": 1,
    }
    checks = check_correctness(
        candidate_graphs,
        {"standard": ring_output, "symmetric": ldmc_output},
        inputs,
        weights,
        padded_m,
        rank,
        device_group,
        cpu_group,
        timer,
    )
    # Retain each local interval, then align by round offline. No per-sample MAX
    # or serialization collective is issued between the two measurements.
    timings = _gather(
        benchmark_graphs(candidate_graphs, warmup_replays, samples, device_barrier),
        cpu_group,
    )
    return {
        "case_id": f"gemm-rs/{m}x{n}x{k}",
        "m": m,
        "n": n,
        "k_per_rank": k,
        "seed": seed,
        "layout": "NT",
        "timer": timer,
        "variants": [
            {
                "name": name,
                "ranks": [
                    {"rank": r, "elapsed_ms": values[name], "checks": checks[r][name]}
                    for r, values in enumerate(timings)
                ],
            }
            for name in candidate_graphs
        ],
    }


def _print_table(raw, metadata):
    import pandas as pd

    results = []
    for case in summarize(raw)["cases"]:
        standard, symmetric = case["variants"]
        # Preserve historical table headers. They describe allocation variants,
        # not observed NCCL algorithms.
        results.append(
            {
                "M": case["m"],
                "N": case["n"],
                "K_per_rank": case["k_per_rank"],
                "K_global": case["k_global"],
                "ring_ll_us": standard["latency_us"]["median"],
                "ldmc_us": symmetric["latency_us"]["median"],
                "ring_ll_tflops": standard["tflops"],
                "ldmc_tflops": symmetric["tflops"],
                "ldmc_speedup": case["symmetric_speedup"],
            }
        )
    print(pd.Series(metadata, name="value").to_string())
    print(
        pd.DataFrame(results).to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )


def _run(args, local_rank, local_world_size):
    import torch
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import get_tp_group, initialize_model_parallel

    world_size = dist.get_world_size()
    if world_size < 2 or world_size % local_world_size:
        raise ValueError("Expected at least two ranks with a uniform worker count")
    os.environ["VLLM_ALLREDUCE_USE_SYMM_MEM"] = "0"
    symm_mem.set_backend("NCCL")
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=world_size)

    tp_group = get_tp_group()
    device_group = tp_group.device_group
    cpu_group = tp_group.cpu_group
    rank = tp_group.rank_in_group
    device = torch.device("cuda", local_rank)
    env = environment(world_size)
    contract = (
        args.m,
        args.n,
        args.k,
        args.num_workspaces,
        args.warmup_replays,
        args.samples,
        local_world_size,
        env,
    )
    comm = tp_group.device_communicator.pynccl_comm
    identity = (contract, rank, dist.get_rank(device_group), comm is not None)
    workers = _gather(identity, cpu_group)
    if len(workers) != world_size or any(
        row != (contract, r, r, True) for r, row in enumerate(workers)
    ):
        raise ValueError(
            "Mismatched GEMM rank, environment, plan or missing PyNccl communicator"
        )
    group_warmup = torch.zeros(1, device=device)
    dist.all_reduce(group_warmup, group=device_group)
    sync_input = torch.zeros(1, device=device)
    sync_output = torch.empty_like(sync_input)

    def device_barrier():
        comm.all_reduce(sync_input, sync_output)

    cases = [
        benchmark_shape(
            m,
            args.n,
            k,
            args.num_workspaces,
            args.warmup_replays,
            args.samples,
            device,
            rank,
            world_size,
            device_group,
            cpu_group,
            device_barrier,
        )
        for k in args.k
        for m in args.m
    ]
    raw = {"format": FORMAT, "environment": env, "cases": cases}
    # Finish all group operations before rank zero opens the output file.
    dist.barrier(group=cpu_group)
    if rank == 0:
        if args.output is not None:
            save_record(args.output, raw)
        else:
            _print_table(
                raw,
                {
                    "world_size": world_size,
                    "local_world_size": local_world_size,
                    "num_nodes": world_size // local_world_size,
                    "backend": dist.get_backend(device_group),
                    "gpu": env["device"],
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "legacy_labels": "ring_ll=standard, ldmc=symmetric (algorithm unverified)",
                },
            )


def main():
    args = parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
    if not 0 <= local_rank < local_world_size:
        raise ValueError("Invalid local torchrun rank")
    import torch
    from vllm.distributed import cleanup_dist_env_and_memory
    from vllm.distributed.parallel_state import init_distributed_environment

    torch.cuda.set_device(local_rank)
    init_distributed_environment()
    try:
        _run(args, local_rank, local_world_size)
    finally:
        cleanup_dist_env_and_memory()


if __name__ == "__main__":
    main()
