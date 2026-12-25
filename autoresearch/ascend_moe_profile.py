"""CLI for MoE trace collection and offline analysis."""

import argparse
import json
import os
import sys
from decimal import InvalidOperation
from pathlib import Path

from autoresearch.ascend.hccl_exchange import verify_exchange
from autoresearch.ascend.moe_manifest import make_manifest, profile_plan
from autoresearch.ascend.moe_trace import analyze, collect
from autoresearch.common.json_io import read_json


def run(action, config, output):
    plan = profile_plan(config, output)
    if action == "manifest":
        return make_manifest(config, plan)
    if action == "collect":
        result = verify_exchange(plan, workload=collect)
    elif action == "analyze":
        result = analyze(plan)
    else:
        raise ValueError("invalid profiler action")
    return {"phase": action, "input_sha256": plan["profile_sha256"], **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["collect", "analyze", "manifest"])
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        result = run(args.action, read_json(args.config), args.output)
        if args.action != "collect" or int(os.getenv("RANK", "0")) == 0:
            print(json.dumps(result, allow_nan=False))
        if args.action == "manifest":
            return 0
        return {"passed": 0, "failed": 1, "not_run": 2}[result["status"]]
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        InvalidOperation,
        RuntimeError,
        ImportError,
    ) as exc:
        print(f"ascend_moe_profile: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
