# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parse rank analysis arguments without loading optional dependencies."""

import argparse
import logging
import sys
from pathlib import Path

from autoresearch.common.json_io import print_json, read_json
from autoresearch.common.validation import finite_number, nonnegative_integer

from .taxonomy import KERNEL_CATEGORIES

SUBCOMMANDS = (
    "overview",
    "ranks",
    "rank",
    "gaps",
    "stack",
    "comm",
    "kernels",
    "phases",
    "memory",
    "diff",
)


def _common(p):
    p.add_argument(
        "--profile-dir",
        help="directory of *.pt.trace.json.gz (one per rank), or a single trace",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="emit JSON: `summary` first, v1 ledger keys, compact per-rank detail",
    )
    p.add_argument(
        "--json-full", action="store_true", help="like --json with full per-rank detail"
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="summary only (the key facts); instant when the analysis cache exists",
    )
    p.add_argument(
        "--no-cache", action="store_true", help="ignore and do not write caches"
    )
    p.add_argument(
        "--cache-dir",
        default=None,
        help="write caches here instead of next to the traces",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="parallel parse workers (default: by cores and RAM)",
    )
    p.add_argument(
        "--gpus-per-node",
        type=int,
        default=None,
        help="GPUs per node for contiguous rank placement (default: unknown)",
    )
    p.add_argument(
        "--link-bw", default=None, help="override nominal GB/s: nvlink=450,net=50"
    )
    p.add_argument(
        "--peak-tflops",
        type=float,
        default=None,
        help="override dense BF16 peak per GPU",
    )
    p.add_argument(
        "--step",
        default=None,
        help="ProfilerStep number to analyze (default: last complete)",
    )
    p.add_argument("--top-n", type=int, default=20)


def make_opts(a):
    o = {
        "no_cache": a.no_cache,
        "cache_dir": a.cache_dir,
        "jobs": a.jobs,
        "gpus_per_node": a.gpus_per_node,
        "peak_tflops": a.peak_tflops,
        "step": a.step,
        "top_n": a.top_n,
    }
    if a.gpus_per_node is not None:
        nonnegative_integer(a.gpus_per_node, "--gpus-per-node", positive=True)
    if a.peak_tflops is not None:
        finite_number(a.peak_tflops, "--peak-tflops")
    if a.link_bw is not None:
        for kv in a.link_bw.split(","):
            key, _, value = kv.partition("=")
            field = key.strip() + "_gbps"
            if field not in ("nvlink_gbps", "net_gbps") or field in o:
                raise ValueError(f"Unknown or duplicate --link-bw key: {key}")
            try:
                o[field] = finite_number(float(value), "--link-bw")
            except ValueError as exc:
                raise ValueError(f"Invalid --link-bw entry: {kv}") from exc
    return o


def _diagnose(argv):
    parser = argparse.ArgumentParser(
        prog="python3 -m autoresearch.profile_analyzer diagnose",
        description="Verify GPU dependency chains or Ascend MoE phase evidence from original rank traces.",
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--findings-only",
        action="store_true",
        help="Emit only the performance findings v1 report",
    )
    args = parser.parse_args(argv)
    from .diagnosis import diagnose

    try:
        report = diagnose(read_json(args.manifest), args.manifest.parent)
        print_json(report["findings"] if args.findings_only else report)
    except (ValueError, OSError, EOFError, OverflowError) as exc:
        parser.exit(1, f"Invalid trace evidence: {exc}\n")
    return 0


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["diagnose"]:
        return _diagnose(argv[1:])
    sub = "overview"
    if argv and argv[0] in SUBCOMMANDS:
        sub = argv.pop(0)
    p = argparse.ArgumentParser(
        epilog="""  diagnose  Verify GPU chains (NumPy) or Ascend MoE phases

Additional commands (standard library only):
  triage    Analyze kernel attribution, overlap and fusion
  compact   Create a CUDA Graph trace for visualization
  bundle    Combine triage reports into Markdown""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        prog=f"python3 -m autoresearch.profile_analyzer [{'|'.join(SUBCOMMANDS)}]",
        description="Profile analyzer: conserved per-rank step-time decomposition "
        "(measurements, not verdicts).",
    )
    _common(p)
    if sub == "overview":
        p.add_argument(
            "--rank", type=int, default=None, help="analyze only this global rank"
        )
    elif sub in ("rank", "gaps", "phases", "memory", "stack"):
        p.add_argument("R", type=int, help="global rank")
        if sub == "gaps":
            p.add_argument("--top", type=int, default=20)
        if sub == "memory":
            p.add_argument("--bins", type=int, default=40)
        if sub == "stack":
            p.add_argument("--t0", type=float, required=True, help="ms from step start")
            p.add_argument("--t1", type=float, required=True, help="ms from step start")
    elif sub == "comm":
        p.add_argument("--dim", default=None)
    elif sub == "kernels":
        p.add_argument(
            "--class", dest="cls", default=None, choices=list(KERNEL_CATEGORIES)
        )
        p.add_argument("--rank", type=int, default=None)
    elif sub == "diff":
        p.add_argument("RUN_A")
        p.add_argument("RUN_B")
    a = p.parse_args(argv)
    if sub == "memory" and a.bins <= 0:
        p.error("--bins must be positive")
    if a.json_full:
        a.json = True
    try:
        opts = make_opts(a)
    except ValueError as exc:
        p.error(str(exc))
    if sub != "diff" and not a.profile_dir:
        p.error("--profile-dir is required")
    try:
        from . import rank_analysis
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        p.error("rank analysis requires NumPy; install the .[profiler] extra")
    return rank_analysis.run(sub, a, opts)
