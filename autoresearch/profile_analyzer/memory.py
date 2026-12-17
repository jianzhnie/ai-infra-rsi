# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Device memory timelines and host-side allocator cleanup analysis."""

import numpy as np

from autoresearch.common.stats import linear_percentile, pct
from autoresearch.profile_analyzer import intervals, taxonomy

GIB = 1024.0**3
UNRESERVED_NOTE = (
    "device total - peak reserved by the caching allocator; NOT device free memory "
    "(NCCL buffers, library workspaces and fragmentation sit outside the allocator)"
)
UNRESERVED_LABEL = (
    "allocator unreserved GiB (device total - peak reserved; NOT device free memory)"
)


def _phase_at(t, psets, phase_order):
    for p in phase_order:
        s = psets.get(p)
        if s is not None and s[0].size and intervals.contains_points(s, [t])[0]:
            return p
    return "other"


def _outermost(r, name_mask, t0, t1):
    """Indices of frames whose name matches, dropping ones nested in an earlier match on the same thread."""
    a = r.a
    if not name_mask.any():
        return np.zeros(0, dtype=np.int64)
    sel = np.flatnonzero(name_mask[a["h_name"]] & (r.h_start < t1) & (r.h_end > t0))
    if sel.size == 0:
        return sel
    keep = []
    for tid in np.unique(a["h_tid"][sel]):
        ss = sel[a["h_tid"][sel] == tid]
        ss = ss[np.lexsort((-a["h_dur"][ss], r.h_start[ss]))]
        run_end = -np.inf
        for i in ss.tolist():
            if r.h_start[i] >= run_end:
                keep.append(i)
                run_end = r.h_end[i]
            else:
                run_end = max(run_end, r.h_end[i])
    return np.array(sorted(keep), dtype=np.int64)


def summary(r, t0, t1, psets, phase_order):
    a = r.a
    out = {}
    total = (r.meta.get("device") or {}).get("total_mem") or 0
    out["device_total_gib"] = total / GIB if total else None
    ts = a["m_ts"]
    if ts.size:
        m = a["m_dev"] == r.device
        if not m.any():
            m = np.ones(ts.size, dtype=bool)
        ts, al, rs = ts[m], a["m_alloc"][m], a["m_resv"][m]
        w = (ts >= t0) & (ts <= t1)
        out["has_memory_events"] = True
        if w.any():
            ia = int(np.argmax(np.where(w, al, -1)))
            ir = int(np.argmax(np.where(w, rs, -1)))
            out["peak_allocated_gib"] = float(al[ia] / GIB)
            out["peak_allocated_t_ms"] = float((ts[ia] - t0) / 1e3)
            out["peak_allocated_phase"] = _phase_at(ts[ia], psets, phase_order)
            out["peak_reserved_gib"] = float(rs[ir] / GIB)
            out["peak_reserved_t_ms"] = float((ts[ir] - t0) / 1e3)
            out["peak_reserved_phase"] = _phase_at(ts[ir], psets, phase_order)
            if total:
                out["allocator_unreserved_gib"] = float((total - rs[ir]) / GIB)
                out["allocator_unreserved_note"] = UNRESERVED_NOTE
        out["trace_peak_allocated_gib"] = float(al.max() / GIB)
        out["trace_peak_reserved_gib"] = float(rs.max() / GIB)
    else:
        out["has_memory_events"] = False
    # allocator churn
    hn = r.hnames
    ec = (
        np.array(
            [taxonomy.host_class(n) == "allocator_cache_release" for n in hn],
            dtype=bool,
        )
        if hn
        else np.zeros(0, bool)
    )
    ecf = _outermost(r, ec, t0, t1)
    out["empty_cache_calls"] = int(ecf.size)
    out["empty_cache_ms"] = float(a["h_dur"][ecf].sum() / 1e3) if ecf.size else 0.0
    al_m = (
        np.array(
            [
                taxonomy.host_class(n) == "blocking_allocation"
                and not taxonomy.is_alloc_api(n)
                for n in hn
            ],
            dtype=bool,
        )
        if hn
        else np.zeros(0, bool)
    )
    alf = _outermost(r, al_m, t0, t1)
    slow = alf[a["h_dur"][alf] >= 5000.0] if alf.size else alf
    out["blocking_alloc_ge5ms_n"] = int(slow.size)
    out["blocking_alloc_ge5ms_ms"] = (
        float(a["h_dur"][slow].sum() / 1e3) if slow.size else 0.0
    )
    api = {}
    am = (a["a_ts"] >= t0) & (a["a_ts"] <= t1)
    for nid, d in zip(a["a_name"][am], a["a_dur"][am], strict=False):
        nm = hn[int(nid)]
        x = api.setdefault(nm, [0, 0.0])
        x[0] += 1
        x[1] += float(d)
    out["allocator_api"] = {
        k: {"count": v[0], "ms": v[1] / 1e3}
        for k, v in sorted(api.items(), key=lambda kv: -kv[1][0])
    }
    out["malloc_free_recorded"] = any(
        ("malloc" in k.lower() or "free" in k.lower()) for k in api
    )
    return out


def timeline(r, t0, t1, bins=40):
    a = r.a
    ts = a["m_ts"]
    if ts.size == 0:
        return []
    m = (a["m_dev"] == r.device) & (ts >= t0) & (ts <= t1)
    ts, al, rs = ts[m], a["m_alloc"][m], a["m_resv"][m]
    if ts.size == 0:
        return []
    edges = np.linspace(t0, t1, bins + 1)
    b = np.clip(np.searchsorted(edges, ts, side="right") - 1, 0, bins - 1)
    out = []
    last_a, last_r = None, None
    for i in range(bins):
        mm = b == i
        if mm.any():
            last_a, last_r = float(al[mm].max() / GIB), float(rs[mm].max() / GIB)
            out.append(
                {
                    "t_ms": (edges[i] - t0) / 1e3,
                    "max_alloc_gib": last_a,
                    "max_reserved_gib": last_r,
                    "samples": int(mm.sum()),
                }
            )
        else:
            out.append(
                {
                    "t_ms": (edges[i] - t0) / 1e3,
                    "max_alloc_gib": last_a,
                    "max_reserved_gib": last_r,
                    "samples": 0,
                }
            )
    return out


# Host cleanup calls are timed whether or not the GPU is idle. Nested calls
# count once through _outermost; allocator API calls nested in cleanup are
# excluded from the separate call total.
CLEANUP_KINDS = (
    (
        "clear_memory",
        ("clear_memory", "clear_cuda_cache", "empty_cuda_cache", "release_memory"),
    ),
    (
        "empty_cache",
        (
            "empty_cache",
            "emptycache",
            "_host_emptycache",
            "release_cached",
            "releasepool",
        ),
    ),
    (
        "gc_collect",
        ("<built-in function collect>", "gc.collect", "gc_collect", "collect_garbage"),
    ),
    ("malloc_trim", ("malloc_trim",)),
)
ALLOC_KEYS = (
    "malloc",
    "free",
    "memcreate",
    "memmap",
    "memrelease",
    "hostalloc",
    "hostregister",
)
CLEANUP_KIND_NAMES = tuple(k for k, _ in CLEANUP_KINDS) + ("alloc_api",)
FLAG_MIN_PCT = 2.0
FLAG_MIN_S = 0.5
FLAG_RATIO = 3.0
FLAG_FLOOR_PCT = 0.5
FLAG_MIN_CALLS = 5
RULE = f"cleanup >= {FLAG_MIN_PCT:.0f}% of step and >= {FLAG_MIN_S:.1f} s, and >= {FLAG_RATIO:.0f}x the other stages' median in time or calls"
LABEL = "memory management (host-side allocator cleanup)"
WHAT = "clear_memory-style helpers, empty_cache, gc.collect, cudaMalloc/cudaFree"


def cleanup_kind(name):
    _path, func = taxonomy.split_frame(name)
    lowered = func.lower()
    for kind, keys in CLEANUP_KINDS:
        if any(key in lowered for key in keys):
            return kind
    return None


def _cleanup_caller(r, i):
    """Innermost non-cleanup frame on the same thread that encloses frame i."""
    a = r.a
    idx = r.thread_frames(int(a["h_tid"][i]))
    start, end = r.h_start[i], r.h_end[i]
    k = np.searchsorted(r.h_start[idx], start, side="right")
    candidates = idx[:k]
    candidates = candidates[(r.h_end[candidates] >= end) & (candidates != i)]
    best, best_duration = None, np.inf
    for candidate in candidates[-64:].tolist():
        name = r.hnames[int(a["h_name"][candidate])]
        if (
            cleanup_kind(name) is None
            and a["h_dur"][candidate] < best_duration
            and not name.startswith("ProfilerStep#")
        ):
            best, best_duration = name, a["h_dur"][candidate]
    return best


def cleanup_window(r, t0, t1, idle):
    """Cleanup facts for one rank's step window and its GPU-idle intervals."""
    a = r.a
    wall = t1 - t0
    host_names = r.hnames
    kinds = [cleanup_kind(name) for name in host_names]
    any_cleanup = (
        np.array([kind is not None for kind in kinds], dtype=bool)
        if host_names
        else np.zeros(0, bool)
    )
    top = _outermost(r, any_cleanup, t0, t1)
    by_kind = {}
    for kind_name in CLEANUP_KIND_NAMES[:-1]:
        kind_mask = (
            np.array([kind == kind_name for kind in kinds], dtype=bool)
            if host_names
            else np.zeros(0, bool)
        )
        frames = _outermost(r, kind_mask, t0, t1)
        if frames.size:
            by_kind[kind_name] = {
                "calls": int(frames.size),
                "s": float(
                    intervals.total(
                        intervals.clip(
                            intervals.union(r.h_start[frames], r.h_end[frames]),
                            t0,
                            t1,
                        )
                    )
                )
                / 1e6,
            }
    cleanup_union = (
        intervals.clip(intervals.union(r.h_start[top], r.h_end[top]), t0, t1)
        if top.size
        else intervals.EMPTY
    )
    alloc_mask = (a["a_ts"] < t1) & (a["a_ts"] + a["a_dur"] > t0)
    if alloc_mask.any():
        alloc_names = np.array(
            [any(key in name.lower() for key in ALLOC_KEYS) for name in host_names],
            dtype=bool,
        )
        alloc_mask &= alloc_names[a["a_name"]]
    alloc_union = (
        intervals.clip(
            intervals.union(
                a["a_ts"][alloc_mask], a["a_ts"][alloc_mask] + a["a_dur"][alloc_mask]
            ),
            t0,
            t1,
        )
        if alloc_mask.any()
        else intervals.EMPTY
    )
    api_in_cleanup = (
        int(intervals.contains_points(cleanup_union, a["a_ts"][alloc_mask]).sum())
        if alloc_mask.any() and cleanup_union[0].size
        else 0
    )
    if alloc_mask.any():
        by_kind["alloc_api"] = {
            "calls": int(alloc_mask.sum()),
            "s": intervals.total(alloc_union) / 1e6,
            "inside_cleanup_calls": api_in_cleanup,
        }
    occupied = (
        intervals.union(
            np.concatenate([cleanup_union[0], alloc_union[0]]),
            np.concatenate([cleanup_union[1], alloc_union[1]]),
        )
        if (cleanup_union[0].size or alloc_union[0].size)
        else intervals.EMPTY
    )
    host_us = intervals.total(occupied)
    idle_us = intervals.overlap_total(occupied, idle)
    calls = int(top.size) + max(int(alloc_mask.sum()) - api_in_cleanup, 0)
    callers = {}
    for i in top[np.argsort(-a["h_dur"][top])][:200].tolist():
        caller = _cleanup_caller(r, i) or "(none)"
        entry = callers.setdefault(caller, [0, 0.0])
        entry[0] += 1
        entry[1] += float(a["h_dur"][i])
    durations = np.sort(a["h_dur"][top])[::-1] / 1e6 if top.size else np.zeros(0)
    return {
        "host_s": host_us / 1e6,
        "pct_of_step": pct(host_us, wall),
        "gpu_idle_s": idle_us / 1e6,
        "gpu_idle_pct_of_step": pct(idle_us, wall),
        "calls": calls,
        "cleanup_frames": int(top.size),
        "by_kind": by_kind,
        "longest_calls_s": [float(value) for value in durations[:5]],
        "callers": [
            {"frame": key, "calls": value[0], "s": value[1] / 1e6}
            for key, value in sorted(callers.items(), key=lambda item: -item[1][1])[:3]
        ],
        "alloc_api_recorded": bool(alloc_mask.any()),
    }


def _median(values):
    return linear_percentile(values, 0.5) if values else 0.0


def stage_view(ranks):
    """Per-stage worst cleanup rank and cross-stage memory-pressure flags."""
    ranks = [
        rank
        for rank in ranks
        if not rank.get("error") and rank["primary"].get("memory_mgmt")
    ]
    if not ranks:
        return {"stages": [], "flagged": [], "rule": RULE, "note": "no analyzed ranks"}
    pp_size = max((rank["coords"].get("pp_size") or 1) for rank in ranks)
    by_stage = {}
    for rank in ranks:
        stage = rank["coords"].get("pp") if pp_size > 1 else None
        by_stage.setdefault(stage, []).append(rank)
    stages = []
    for stage in sorted(by_stage, key=lambda value: (value is None, value)):
        worst = max(
            by_stage[stage], key=lambda rank: rank["primary"]["memory_mgmt"]["host_s"]
        )
        management = worst["primary"]["memory_mgmt"]
        stages.append(
            {
                "pp": stage,
                "rank": worst["coords"].get("rank"),
                "ranks": [rank["coords"].get("rank") for rank in by_stage[stage]],
                "wall_s": worst["primary"]["window"]["wall_us"] / 1e6,
                "host_s": management["host_s"],
                "pct_of_step": management["pct_of_step"],
                "gpu_idle_s": management["gpu_idle_s"],
                "calls": management["calls"],
                "by_kind": management["by_kind"],
                "callers": management["callers"],
                "peak_allocated_gib": worst["primary"]["memory"].get(
                    "peak_allocated_gib"
                ),
            }
        )
    out = {"pp_size": pp_size, "stages": stages, "flagged": [], "rule": RULE}
    if pp_size <= 1 or len(stages) < 2:
        out["note"] = (
            f"no stage comparison: {('PP=1' if pp_size <= 1 else f'only {int(len(stages)):d} of {int(pp_size):d} pipeline stages profiled')!s}"
        )
        return out
    for stage in stages:
        others = [candidate for candidate in stages if candidate is not stage]
        floor_s = FLAG_FLOOR_PCT / 100.0 * stage["wall_s"]
        median_time = max(_median([other["host_s"] for other in others]), floor_s)
        median_calls = max(
            _median([other["calls"] for other in others]), FLAG_MIN_CALLS
        )
        big = stage["pct_of_step"] >= FLAG_MIN_PCT and stage["host_s"] >= FLAG_MIN_S
        if big and (
            stage["host_s"] >= FLAG_RATIO * median_time
            or stage["calls"] >= FLAG_RATIO * median_calls
        ):
            stage["flag"] = "stage memory-pressure stall"
            out["flagged"].append(
                {
                    "pp": stage["pp"],
                    "rank": stage["rank"],
                    "host_s": stage["host_s"],
                    "pct_of_step": stage["pct_of_step"],
                    "gpu_idle_s": stage["gpu_idle_s"],
                    "calls": stage["calls"],
                    "others_host_s": [other["host_s"] for other in others],
                    "others_calls": [other["calls"] for other in others],
                    "ratio_time": stage["host_s"] / median_time
                    if median_time
                    else None,
                    "peak_allocated_gib": stage["peak_allocated_gib"],
                    "others_peak_allocated_gib": [
                        other["peak_allocated_gib"] for other in others
                    ],
                }
            )
    return out
