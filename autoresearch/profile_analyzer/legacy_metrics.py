# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preserve the whole-trace v1 ledger alongside the selected window metrics."""

import numpy as np

from . import intervals, memory, taxonomy


def v1_compat(r):
    """Quantities v1 reported, computed the v1 way (whole trace, GPU active span)."""
    a = r.a
    out = {}
    kn = r.knames
    kind = a["g_kind"]
    dur = a["g_dur"]
    names = a["g_name"]
    n = kind.size
    if n == 0:
        return {"gpu_util_pct": 0.0, "gpu_idle_pct": 100.0, "total_kernel_ms": 0.0}
    cat_tot, cat_cnt = {}, {}
    per_name = np.bincount(names[kind == 0], weights=dur[kind == 0], minlength=len(kn))
    per_cnt = np.bincount(names[kind == 0], minlength=len(kn))
    for i in np.flatnonzero(per_cnt):
        c = taxonomy.v1_category(kn[i])
        cat_tot[c] = cat_tot.get(c, 0.0) + per_name[i]
        cat_cnt[c] = cat_cnt.get(c, 0) + int(per_cnt[i])
    for i in np.flatnonzero(kind != 0):
        c = taxonomy.v1_copy_category(kn[int(names[i])], kind[i] == 2)
        cat_tot[c] = cat_tot.get(c, 0.0) + dur[i]
        cat_cnt[c] = cat_cnt.get(c, 0) + 1
    total = sum(cat_tot.values()) or 1.0
    s, e = intervals.union(a["g_ts"], a["g_ts"] + dur)
    busy = float((e - s).sum())
    span = float(e[-1] - s[0]) if s.size else 0.0
    gaps = np.sort(s[1:] - e[:-1])[::-1] if s.size > 1 else np.zeros(0)
    lower = [x.lower() for x in kn]
    is_nccl = np.array(["nccl" in x for x in lower], dtype=bool)
    is_dep = np.array(["deep_ep" in x for x in lower], dtype=bool)
    is_p2p = np.array(
        [
            ("sendrecv" in x or "_send" in x or "_recv" in x)
            and ("nccl" in x or "deep_ep" in x)
            for x in lower
        ],
        dtype=bool,
    )
    k = kind == 0
    nccl_us = float(dur[k & is_nccl[names]].sum())
    dep_us = float(dur[k & is_dep[names]].sum())
    cm = k & (is_nccl[names] | is_dep[names])
    cu = intervals.union(a["g_ts"][cm], a["g_ts"][cm] + dur[cm])
    pm = k & is_p2p[names]
    pu = intervals.union(a["g_ts"][pm], a["g_ts"][pm] + dur[pm])
    top_names = np.argsort(-per_name)[:5]
    cats = sorted(cat_tot.items(), key=lambda kv: -kv[1])
    out.update(
        {
            "gpu_util_pct": round(busy / span * 100, 2) if span else 0.0,
            "gpu_idle_pct": round(100 - busy / span * 100, 2) if span else 100.0,
            "gpu_active_span_ms": round(span / 1e3, 1),
            "gpu_busy_ms": round(busy / 1e3, 1),
            "total_kernel_ms": round(total / 1000, 2),
            "comm_pct_of_kernel": round((nccl_us + dep_us) / total * 100, 2),
            "nccl_ms": round(nccl_us / 1000, 2),
            "deep_ep_ms": round(dep_us / 1000, 2),
            "profile_top_categories": {
                c: round(v / total * 100, 2) for c, v in cats[:8]
            },
            "profile_all_categories_ms": {c: round(v / 1000, 1) for c, v in cats},
            "profile_all_categories_count": {c: cat_cnt.get(c, 0) for c, _ in cats},
            "profile_top_kernels": [
                {
                    "kernel": kn[i][:90],
                    "pct": round(per_name[i] / total * 100, 2),
                    "count": int(per_cnt[i]),
                }
                for i in top_names
                if per_cnt[i] > 0
            ],
            "top_gaps_us": [round(float(g), 1) for g in gaps[:5]],
            "collective_wait_pct_of_span": round(intervals.total(cu) / span * 100, 2)
            if span
            else 0.0,
            "p2p_wait_pct_of_span": round(intervals.total(pu) / span * 100, 2)
            if span
            else 0.0,
        }
    )
    reserved = a["m_resv"][a["m_dev"] == r.device]
    if reserved.size:
        gib = memory.GIB
        tot_mem = r.meta["device"].get("total_mem") or 0
        pr = float(reserved.max())
        out["peak_reserved_gib"] = round(pr / gib, 2)
        out["device_total_gib"] = round(tot_mem / gib, 2) if tot_mem else None
        out["allocator_unreserved_gib"] = (
            round((tot_mem - pr) / gib, 2) if tot_mem else None
        )
        out["allocator_unreserved_note"] = memory.UNRESERVED_NOTE
    else:
        out["peak_reserved_gib"] = None
        tot_mem = r.meta["device"].get("total_mem") or 0
        out["device_total_gib"] = round(tot_mem / 1024.0**3, 2) if tot_mem else None
        out["allocator_unreserved_gib"] = None
    return out


def rank_ledger(rank, res):
    """Enrich the original GPU metrics with host and allocation data for the primary window."""
    meta = rank.meta
    v1 = v1_compat(rank)
    p = res["primary"]
    v1.update(
        {
            "rank_name": f"rank{res['rank']}",
            "gpu_name": (meta.get("device") or {}).get("name"),
            "world_size": (meta.get("dist") or {}).get("world_size"),
            "host_stall_ms": round(p["buckets_us"]["host_total"] / 1e3, 2),
            "host_stall_pct_of_span": round(
                p["buckets_us"]["host_total"] / p["window"]["wall_us"] * 100, 2
            ),
            "host_top_frames": [
                {
                    "frame": v["top_frames"][0]["frame"][:90],
                    "class": c,
                    "ms": round(v["us"] / 1e3, 1),
                    "count": v["n_calls"],
                }
                for c, v in sorted(
                    p["host_classes"].items(), key=lambda kv: -kv[1]["us"]
                )[:6]
                if v["top_frames"]
            ],
            "host_time_by_class_ms": {
                c: round(v["us"] / 1e3, 1) for c, v in p["host_classes"].items()
            },
            "blocking_alloc_count": p["memory"]["blocking_alloc_ge5ms_n"],
            "blocking_alloc_ms": round(p["memory"]["blocking_alloc_ge5ms_ms"], 1),
        }
    )
    return v1
