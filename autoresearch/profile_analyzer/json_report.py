# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable profiler schema, detail levels and terminal-friendly JSON rendering."""

import json

import numpy as np

from . import decompose, overview, run_metrics

SCHEMA = "profile_analyzer/v2.2"


def jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def run_json(run, full=False, quick=False):
    """`summary` first (the key facts), then v1 ledger keys, then detail. Compact per-rank detail unless full."""
    rs = run_metrics.ok_ranks(run)
    prim = rs[0] if rs else None
    _, summ = overview.build(run)
    out = {
        "summary": summ,
        "schema": SCHEMA,
        "analysis_version": decompose.ANALYSIS_VERSION,
        "profile_dir": run["dir"],
        "detail": "full"
        if full
        else (
            "summary only (--quick)"
            if quick
            else "compact (--json-full adds all gaps, kernels, per-rank v1 keys)"
        ),
    }
    if quick:
        return out
    if prim is not None:
        out.update(
            prim["v1"]
        )  # v1 top-level keys (ledger compatibility) for the lowest profiled rank
    out["coverage"] = run["coverage"]
    out["pipeline"] = run["pipeline"]
    out["contrasts"] = run["contrasts"]
    out["memory_mgmt"] = run.get("memory_mgmt")
    out["comm_by_dim"] = run_metrics.comm_by_dim(run)
    out["ranks"] = [
        ({k: v for k, v in r.items() if k != "_key"} if full else compact_rank(r))
        for r in run["ranks"]
    ]
    out["duplicates_skipped"] = run["duplicates_skipped"]
    return out


def compact_rank(r):
    if r.get("error"):
        return {k: r.get(k) for k in ("rank", "path", "error")}
    out = {
        k: r[k]
        for k in (
            "rank",
            "path",
            "coords",
            "device",
            "flags",
            "windows",
            "comm_meta",
            "cache",
        )
        if k in r
    }
    p = r["primary"]
    pc = {
        k: p[k]
        for k in (
            "window",
            "buckets_us",
            "conservation",
            "gpu_busy_us",
            "gpu_idle_us",
            "compute",
            "comm",
            "memcpy",
            "idle",
            "phases",
            "phase_method",
            "microbatches",
            "memory",
            "kernel_share",
            "p2p",
            "optimizer",
            "comm_bw",
            "memory_mgmt",
        )
        if k in p
    }
    pc["host_classes"] = {
        c: {"us": v["us"], "n_calls": v["n_calls"], "top_frames": v["top_frames"][:2]}
        for c, v in p["host_classes"].items()
    }
    pc["gaps_top"] = p["gaps_top"][:5]
    k = dict(p["kernels"])
    k["top"] = (k.get("top") or [])[:10]
    pc["kernels"] = k
    out["primary"] = pc
    out["per_step"] = r.get("per_step")
    return out


def dumps(o):
    return json.dumps(o, default=jsonable)


def dump_json(out):
    """Render JSON with one top-level field per line for terminal inspection."""
    parts = []
    for name, value in out.items():
        if name == "summary" and isinstance(value, dict):
            summary_fields = []
            for field_name, field_value in value.items():
                if isinstance(field_value, list) and field_value:
                    rows = ",\n".join("   " + dumps(row) for row in field_value)
                    summary_fields.append(f"  {json.dumps(field_name)}: [\n{rows}\n  ]")
                else:
                    summary_fields.append(
                        f"  {json.dumps(field_name)}: {dumps(field_value)}"
                    )
            fields = ",\n".join(summary_fields)
            parts.append(f' "summary": {{\n{fields}\n }}')
        elif name == "ranks" and isinstance(value, list) and value:
            rows = ",\n".join("  " + dumps(row) for row in value)
            parts.append(f' "ranks": [\n{rows}\n ]')
        else:
            parts.append(f" {json.dumps(name)}: {dumps(value)}")
    return "{\n" + ",\n".join(parts) + "\n}"
