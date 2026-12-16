"""Command-line dispatch for offline performance summaries."""

import argparse
import json
from pathlib import Path

from autoresearch.performance import kernels, rl, serving, training

COMMANDS = {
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
        if name == "serving":
            command.add_argument("--window-seconds", type=float, required=True)
            command.add_argument("--slo", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        record = json.loads(args.input.read_text(encoding="utf-8"))
        if args.command == "serving":
            slo = json.loads(args.slo.read_text(encoding="utf-8"))
            result = args.handler(record, args.window_seconds, slo)
        else:
            result = args.handler(record)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Invalid {args.label}: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
