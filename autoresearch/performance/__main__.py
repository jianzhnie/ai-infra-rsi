"""Command-line dispatch for offline performance summaries."""

import argparse
from pathlib import Path

from autoresearch.benchmarks import evidence as gemm
from autoresearch.common.json_io import print_json, read_json
from autoresearch.performance import (
    kernels,
    log_adapters,
    model_preflight,
    rl,
    serving,
    training,
    training_sweep,
)
from autoresearch.performance.layouts import hyperparallel_plan, parser_check, search
from autoresearch.performance.serving.sweep import screen_serving

COMMANDS = {
    "hp-parser": (
        parser_check.check_parser,
        "HyperParallel parser",
        "Check a trusted YAML with the target parser.",
    ),
    "hp-progress": (
        log_adapters.read_progress,
        "HyperParallel progress",
        "Audit HyperParallel callback text.",
    ),
    "vllm-details": (
        log_adapters.audit_vllm,
        "vLLM details",
        "Audit detailed bench serve records.",
    ),
    "training-log": (
        log_adapters.training_log,
        "training log",
        "Convert HyperParallel rank exports.",
    ),
    "serving-log": (
        log_adapters.serving_log,
        "serving log",
        "Convert vLLM-Ascend request exports.",
    ),
    "parallel-plan": (
        hyperparallel_plan.plan_layouts,
        "parallel plan",
        "Export HyperParallel config patches and rank groups.",
    ),
    "parallel-search": (
        search.search_layouts,
        "parallel search",
        "Screen dense and MoE parallel layouts.",
    ),
    "training-sweep": (
        training_sweep.summarize_training_sweep,
        "training sweep",
        "Compare matched complete updates.",
    ),
    "serving-sweep": (
        screen_serving,
        "serving sweep",
        "Screen configurations across matched request replays.",
    ),
    "model-preflight": (
        model_preflight.check_model,
        "model manifest",
        "Audit HF config and checkpoint key mappings.",
    ),
    "mfu": (training.compute_utilization, "MFU ledger", "Compute model MFU/HFU."),
    "context-parallel": (
        training.summarize_context_parallel,
        "CP record",
        "Summarize context-parallel work skew.",
    ),
    "pipeline-schedule": (
        training.summarize_pipeline,
        "pipeline record",
        "Estimate pipeline critical-path bounds.",
    ),
    "moe-load": (
        training.summarize_load,
        "MoE load records",
        "Summarize expert, rank, and node token skew.",
    ),
    "serving": (
        serving.summarize_requests,
        "serving records",
        "Summarize serving requests and SLO goodput.",
    ),
    "serving-curve": (
        serving.summarize_curve,
        "serving curve",
        "Compare measured serving load points.",
    ),
    "serving-capacity": (
        serving.select_capacity,
        "capacity record",
        "Select a measured serving configuration.",
    ),
    "kv-cache": (
        serving.summarize_kv_cache,
        "KV cache records",
        "Summarize prefix hits and block utilization.",
    ),
    "speculative-decoding": (
        serving.summarize_speculative,
        "speculative records",
        "Compare speculative decoding cost and output evidence.",
    ),
    "gemm": (
        gemm.summarize,
        "GEMM evidence",
        "Recompute BF16 GEMM or GEMM + reduce-scatter device timings.",
    ),
    "graph-execution": (
        kernels.summarize_graph,
        "graph records",
        "Compare eager and graph replay records.",
    ),
    "kernel-fusion": (
        kernels.summarize_fusion,
        "fusion records",
        "Compare fusion traffic, launches, and numerics.",
    ),
    "quantization": (
        kernels.summarize_quantization,
        "quantization records",
        "Evaluate quality, execution, speed, and memory gates.",
    ),
    "rl-rollout": (
        rl.summarize_rollout,
        "rollout records",
        "Summarize accepted samples per device-hour.",
    ),
    "rl-iteration": (
        rl.summarize_iterations,
        "RL iterations",
        "Summarize complete RL iterations.",
    ),
}


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m autoresearch.performance",
        description=__doc__,
        usage="%(prog)s <command> input.json [options]",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, (handler, label, description) in COMMANDS.items():
        command = subparsers.add_parser(name, help=description, description=description)
        command.add_argument("input", type=Path, help="JSON input records")
        command.set_defaults(handler=handler, label=label)
        if name == "gemm":
            command.add_argument(
                "--candidate", type=Path, help="Compare a matching raw candidate run"
            )
        if name == "hp-parser":
            command.add_argument("--observed", type=Path)
            command.add_argument("--yaml", type=Path, required=True)
            command.add_argument("--index", type=int, default=0)
        if name == "parallel-plan":
            command.add_argument("--evidence", type=Path)
        if name == "model-preflight":
            command.add_argument("--config", type=Path, required=True)
            command.add_argument("--index", type=Path, required=True)
        if name == "serving":
            command.add_argument("--window-seconds", type=float, required=True)
            command.add_argument("--slo", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "hp-progress":
            with args.input.open(encoding="utf-8") as lines:
                print_json(args.handler(lines))
            return
        record = read_json(args.input)
        if args.command == "hp-parser":
            result = args.handler(record, args.yaml, args.index, args.observed)
        elif args.command == "parallel-plan" and args.evidence:
            evidence = read_json(args.evidence)
            if evidence is None:
                raise ValueError("Expected evidence object")
            result = args.handler(record, evidence)
        elif args.command == "gemm" and args.candidate:
            result = kernels.compare_gemm(record, read_json(args.candidate))
        elif args.command == "model-preflight":
            result = args.handler(record, read_json(args.config), read_json(args.index))
        elif args.command == "serving":
            slo = read_json(args.slo)
            result = args.handler(record, args.window_seconds, slo)
        else:
            result = args.handler(record)
        print_json(result)
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(1, f"Invalid {args.label}: {error}\n")


if __name__ == "__main__":
    main()
