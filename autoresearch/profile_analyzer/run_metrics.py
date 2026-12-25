# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-rank coverage and communication statistics shared by text and JSON."""

from autoresearch.performance.findings import aligned_rank_times

from . import pipeline, taxonomy


def ok_ranks(run):
    return [r for r in run["ranks"] if not r.get("error")]


def aligned_steps(run):
    """Compare per-rank durations only. Local clocks need not share an epoch."""
    ranks = ok_ranks(run)
    if not ranks or len(ranks) != len(run["ranks"]) or run["duplicates_skipped"]:
        return []
    world = len(ranks)
    if any(r["coords"].get("world_size") != world for r in ranks):
        return []
    if {r["rank"] for r in ranks} != set(range(world)):
        return []
    by_step = {}
    for r in ranks:
        for window in r["windows"]:
            if window["source"] == "ProfilerStep annotation":
                by_step.setdefault(window["step"], {})[r["rank"]] = (
                    window["t1"] - window["t0"]
                )
    rows = []
    for name, times in by_step.items():
        if len(times) == world:
            rows.append({"step": name, **aligned_rank_times(times, world)})
    return rows


def coverage(run):
    rs = ok_ranks(run)
    cov = {
        "aligned_steps": aligned_steps(run),
        "ranks_profiled": [r["coords"].get("rank") for r in rs],
        "errors": [
            {"path": r["path"], "error": r["error"]}
            for r in run["ranks"]
            if r.get("error")
        ],
    }
    if not rs:
        return cov
    ws = max((r["coords"].get("world_size") or 0) for r in rs)
    cov["world_size"] = ws
    pps = max((r["coords"].get("pp_size") or 1) for r in rs)
    cov["pp_size"] = pps
    cov["pp_stages_covered"] = sorted(
        {r["coords"].get("pp") for r in rs if r["coords"].get("pp") is not None}
    )
    cov["steps"] = sorted({r["primary"]["window"]["step"] for r in rs})
    cov["steps_per_rank"] = max(len(r["windows"]) for r in rs)
    cov["window_source"] = sorted({r["primary"]["window"]["source"] for r in rs})
    ev = {}
    ev["python_stacks"] = all(
        r["event_counts"].get("python_function", 0) > 0 for r in rs
    )
    ev["shapes"] = all(bool(r["flags"].get("record_shapes")) for r in rs)
    ev["memory_events"] = all(
        r["primary"]["memory"].get("has_memory_events") for r in rs
    )
    ev["flops_ops"] = sum(r.get("flops_ops", 0) for r in rs)
    ev["cuda_runtime"] = all(r["event_counts"].get("cuda_runtime", 0) > 0 for r in rs)
    ev["malloc_free_api"] = any(
        r["primary"]["memory"].get("malloc_free_recorded") for r in rs
    )
    nk = sum(r["comm_meta"]["n"] for r in rs)
    ninf = sum(r["comm_meta"]["no_pg"] for r in rs)
    ev["nccl_kernels"] = nk
    ev["nccl_pg_metadata_pct"] = (100.0 * (nk - ninf) / nk) if nk else None
    ev["nccl_inferred"] = {}
    for r in rs:
        for k, v in r["comm_meta"]["inferred"].items():
            ev["nccl_inferred"][k] = ev["nccl_inferred"].get(k, 0) + v
    cov["events"] = ev
    # Per-rank detail remains useful even when the chosen windows cannot
    # support a common communication average or pipeline-stage comparison.
    blind = []
    conflict = len({r["coords"].get("world_size") for r in rs}) > 1
    cov["aggregate_blocked"] = (
        bool(run["duplicates_skipped"]) or len(cov["steps"]) > 1 or conflict
    )
    if conflict:
        blind.append("Ranks disagree on world_size")
    if cov["aggregate_blocked"]:
        blind.append("Omitted cross-rank aggregates for incompatible trace inputs")
    if run["duplicates_skipped"]:
        blind.append(
            "Duplicate rank traces: inspect duplicates_skipped before comparing steps"
        )
    if len(cov["steps"]) > 1:
        blind.append(
            "Different primary steps across ranks: choose a common --step before comparing"
        )
    if not cov["aligned_steps"]:
        blind.append("No unambiguous ProfilerStep covering the entire declared world")
    if ws and len(rs) < ws:
        blind.append(
            f"ranks not profiled: {int(ws - len(rs)):d} of {int(ws):d}; per-rank numbers cover only the listed ranks -> SLIME_PROFILE_ALL_RANKS=1 (profile all ranks)"
        )
    if pps > 1 and len(cov["pp_stages_covered"]) < pps:
        miss = [p for p in range(pps) if p not in cov["pp_stages_covered"]]
        blind.append(
            f"pipeline stages without a trace: {','.join(f'pp{int(p):d}' for p in miss)} -> the critical stage may be unprofiled"
        )
    if not ev["python_stacks"]:
        blind.append(
            "no python stacks: idle time resolves only to cpu_op/annotation names (gc, empty_cache, data "
            "loading callers invisible) -> with_stack=True (SLIME_PROFILE_WITH_STACK=1)"
        )
    if not ev["memory_events"]:
        blind.append(
            "no [memory] events: peak memory unknown -> profile_memory=True (SLIME_PROFILE_MEMORY=1)"
        )
    blind.append(
        "device free memory is not in the trace; allocator unreserved (device total - peak reserved) is "
        "NOT device free memory and overstates it (NCCL buffers, workspaces, fragmentation)"
    )
    if not ev["flops_ops"]:
        blind.append(
            "no FLOPs recorded: achieved TFLOP/s unknown -> with_flops=True (SLIME_PROFILE_WITH_FLOPS=1); "
            "TE / custom GEMMs report no FLOPs even then"
        )
    if not ev["malloc_free_api"]:
        blind.append(
            "cudaMalloc/cudaFree not in the trace: allocator churn visible only as blocking allocations "
            "and empty_cache calls"
        )
    if ninf:
        inf = ", ".join(
            f"{k!s} {int(v):d}"
            for k, v in sorted(ev["nccl_inferred"].items())
            if k != "deepep-kernel"
        )
        blind.append(
            f"{int(ninf):d} NCCL kernels carry no process-group metadata; dimension inferred ({inf!s})"
        )
    blind.append(
        "bus bandwidth = bytes / kernel duration, and kernel duration includes waiting for peers -> "
        "a lower bound on link speed, not a link measurement; PP p2p transfer time is only estimated "
        "(bytes / nominal link bandwidth)"
    )
    outside = [
        (
            r["coords"].get("rank"),
            r.get("outside_window_us", 0.0),
            r["primary"]["window"]["wall_us"],
        )
        for r in rs
        if r.get("outside_window_us", 0.0) > 0.05 * r["primary"]["window"]["wall_us"]
    ]
    if outside:
        blind.append(
            f"GPU activity outside the analyzed step window(s) is not decomposed: {', '.join((f'rank {k} {o / 1000000.0:.1f} s' for k, o, _ in outside[:6]))} -> inspect the raw trace or profile whole steps only"
        )
    if cov["steps_per_rank"] <= 1:
        blind.append(
            "one profiled step per rank: step-to-step variance unknown (profile >= 2 steps)"
        )
    blind.append(
        "host threads that launch no kernels (e.g. a gc/logging thread) are not used to attribute idle time"
    )
    cov["blind_spots"] = blind
    return cov


def _cnt(x):
    return (f"{int(round(x)):d}") if x >= 1 else (f"{x:.1f}")


def comm_by_dim(run):
    if run["coverage"].get("aggregate_blocked"):
        return []
    rs = ok_ranks(run)
    n = float(len(rs)) or 1.0
    rows = []
    for dim in taxonomy.COMM_DIMS:
        tot = {
            "count": 0,
            "sum_us": 0.0,
            "union_us": 0.0,
            "exposed_us": 0.0,
            "bytes": 0.0,
        }
        bus_b, bus_t = 0.0, 0.0
        exps, colls, place, nom = [], {}, set(), []
        for r in rs:
            c = r["primary"]["comm"][dim]
            tot["sum_us"] += c["sum_us"]
            tot["union_us"] += c["union_us"]
            tot["exposed_us"] += c["exposed_us"]
            tot["count"] += c["count"]
            exps.append(c["exposed_us"])
            for ct, v in (r["primary"]["comm_bw"].get(dim) or {}).items():
                colls[ct] = colls.get(ct, 0) + v["count"]
                tot["bytes"] += v["bytes"]
                # Count only timed collectives with known bus bytes in both sums.
                if v.get("bus_bytes") and v.get("bw_time_us"):
                    bus_b += v["bus_bytes"]
                    bus_t += v["bw_time_us"]
                place.add(v["placement"])
                if v["nominal_gbps"]:
                    nom.append(v["nominal_gbps"])
        if tot["count"] == 0:
            continue
        busbw = bus_b / (bus_t * 1e-6) / 1e9 if bus_t > 0 else None
        placement = (
            "unknown"
            if not place or "unknown" in place
            else (next(iter(place)) if len(place) == 1 else "mixed")
        )
        nomv = (
            nom[0]
            if len(set(nom)) == 1 and placement not in ("mixed", "unknown")
            else None
        )
        rows.append(
            {
                "dim": dim,
                "colls": ", ".join(
                    f"{k} {_cnt(v / n)}"
                    for k, v in sorted(colls.items(), key=lambda kv: -kv[1])
                ),
                "gb": tot["bytes"] / n / 1e9,
                "sum_us": tot["sum_us"] / n,
                "union_us": tot["union_us"] / n,
                "exposed_us": tot["exposed_us"] / n,
                "exposed_min_us": min(exps),
                "exposed_max_us": max(exps),
                "busbw": busbw,
                "bw_cov": (bus_t / tot["sum_us"]) if tot["sum_us"] else 0.0,
                "placement": placement,
                "vs_nominal": (busbw / nomv) if (busbw and nomv) else None,
            }
        )
    return rows


def match_ranks(run_a, run_b):
    """Pair by role only if each role identifies one rank on each side."""
    left, right = ok_ranks(run_a), ok_ranks(run_b)
    a = {pipeline.role_key(r["coords"]): r for r in left}
    b = {pipeline.role_key(r["coords"]): r for r in right}
    how = "role (pp, tp, cp, ep, dp)"
    ambiguous = len(a) != len(left) or len(b) != len(right)
    # Missing group metadata must never pair different global ranks as the same role.
    missing = pipeline.role_key({})
    if missing in a and missing in b and a[missing]["rank"] != b[missing]["rank"]:
        ambiguous = True
    if ambiguous or a.keys().isdisjoint(b):
        a = {r["rank"]: r for r in left if r["rank"] is not None}
        b = {r["rank"]: r for r in right if r["rank"] is not None}
        how = (
            "global rank (ambiguous roles)"
            if ambiguous
            else "global rank (roles differ between runs)"
        )
    pairs = [(r, b[key]) for key, r in a.items() if key in b]
    pairs.sort(
        key=lambda pair: (
            pair[0]["coords"].get("pp") is None,
            pair[0]["coords"].get("pp") or 0,
            pair[0]["coords"].get("rank") or 0,
        )
    )
    return pairs, how, len(left) - len(pairs), len(right) - len(pairs)
