# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-rank text views and the original rank report entry points."""

from autoresearch.common.stats import pct

from . import overview as run_overview
from . import pipeline, taxonomy
from .formatting import HOST_LABELS, pp_of, trunc
from .rank_report import (
    gaps_text,
    memory_text,
    phases_text,
    rank_detail,
    ranks_table,
    share_table,
    stack_text,
)
from .rank_report import (
    seconds as s_,
)
from .run_metrics import comm_by_dim, coverage, match_ranks, ok_ranks

__all__ = [
    "comm_by_dim",
    "comm_text",
    "coverage",
    "diff_text",
    "gaps_text",
    "kernels_text",
    "memory_text",
    "overview",
    "phases_text",
    "rank_detail",
    "ranks_table",
    "s_",
    "share_table",
    "stack_text",
]


def overview(run, top_contrasts=5, quick=False):
    """Summary (key facts, first ~40 lines) then detail sections."""
    L, _ = run_overview.build(run)
    rs = ok_ranks(run)
    if quick or not rs:
        if quick:
            L.append(
                "(--quick: summary only; run without --quick for coverage, kernel shares, pipeline, comm, memcpy "
                "and host detail)"
            )
        return "\n".join(L)
    L.append("")
    L.append("======== detail ========")
    L.append(f"traces ({int(len(run['ranks'])):d}, rank order):")
    shown = run["ranks"] if len(run["ranks"]) <= 8 else run["ranks"][:6]
    for r in shown:
        L.append(
            f"  rank {r.get('rank', '?')!s:<4} {r['path']!s}{('  ERROR: ' + r['error'] if r.get('error') else '')!s}"
        )
    if len(run["ranks"]) > len(shown):
        L.append(f"  ... {int(len(run['ranks']) - len(shown)):d} more (see `ranks`)")
    cov = run["coverage"]
    L.append("")
    L.append("== Coverage ==")
    L.append(
        f"ranks profiled: {int(len(rs)):d} of world {cov.get('world_size')!s}: {trunc(cov['ranks_profiled'], 90)!s}"
    )
    if cov.get("pp_size", 1) > 1:
        L.append(
            f"pipeline stages covered: {','.join(f'pp{int(p):d}' for p in cov['pp_stages_covered'])!s} of PP={int(cov['pp_size']):d}"
        )
    L.append(
        f"step window: {','.join(cov['steps'])!s}; {int(cov['steps_per_rank']):d} step(s) per trace; {'; '.join(cov['window_source'])!s}"
    )
    ev = cov["events"]

    L.append(
        f"""events: python stacks {run_overview.yn(ev["python_stacks"])} | shapes {run_overview.yn(ev["shapes"])} | [memory] {run_overview.yn(ev["memory_events"])} | FLOPs {run_overview.yn(ev["flops_ops"])} | CUDA runtime {run_overview.yn(ev["cuda_runtime"])} | cudaMalloc/Free {run_overview.yn(ev["malloc_free_api"])} | NCCL PG metadata {(f"{ev['nccl_pg_metadata_pct']:.1f}%" if ev["nccl_pg_metadata_pct"] is not None else "n/a")}"""
    )
    L.append("cannot answer from this trace (-> what would):")
    for b in cov["blind_spots"]:
        L.append("  - " + b)
    L.append(
        "host = idle >= 1 ms spanned by a host frame on a kernel-launching thread; unattr = idle >= 1 ms with no "
        "such frame (or only step-level frames); fine = idle intervals < 1 ms"
    )
    multi = [r for r in rs if len(r.get("per_step") or []) > 1]
    if multi:
        r0 = multi[0]
        L.append(
            f"""per-step walls (rank {r0["coords"].get("rank")}): {", ".join(f"{x['step'].split('#')[-1]} {x['wall_us'] / 1000000.0:.2f} s" for x in r0["per_step"])}; tables show the last complete step (--step N selects another)"""
        )
    ks = [r["primary"]["kernels"] for r in rs if r["primary"]["kernels"].get("count")]
    if ks:
        lb = [
            pct(
                r["primary"]["idle"]["launch_api_overlap_idle_us"],
                r["primary"]["window"]["wall_us"],
            )
            for r in rs
        ]
        L.append(
            f"kernels: median {min(k['median_us'] for k in ks):.1f}-{max(k['median_us'] for k in ks):.1f} us, {min(k['small_lt10us_count_pct'] for k in ks):.0f}-{max(k['small_lt10us_count_pct'] for k in ks):.0f}% of launches < 10 us; GPU idle while host in launch APIs {min(lb):.1f}-{max(lb):.1f}% of wall"
        )

    L.append("")
    L += share_table(rs)

    pv = run["pipeline"]
    if pv.get("pp_size", 1) > 1 and pv.get("stages"):
        L.append("")
        L.append(
            f"== Pipeline (PP={int(pv['pp_size']):d}, {pv.get('microbatches') or '?'!s} microbatches) =="
        )
        L.append(
            f"{'stage'!s:<6} {'ranks'!s:<10} {'wall s'!s:>8} {'work s'!s:>8} {'PP exposed s'!s:>11} {'host s'!s:>8} {'peak GiB'!s:>9} {'p2p-kern s'!s:>11} {'xfer-est'!s:>9}  {'waits on (receives from)'!s}"
        )
        for st in pv["stages"]:
            L.append(
                f"""{f"pp{int(st['pp']):d}"!s:<6} {trunc(",".join(str(x) for x in st["ranks"]), 10)!s:<10} {st["wall_us"] / 1000000.0:8.2f} {st["work_us"] / 1000000.0:8.2f} {st["p2p_wait_us"] / 1000000.0:11.2f} {st["host_stall_us"] / 1000000.0:8.2f} {(f"{st['peak_alloc_gib']:.1f}" if st["peak_alloc_gib"] is not None else "n/a")!s:>9} {st.get("p2p_kernel_us", 0.0) / 1000000.0:11.2f} {st.get("p2p_transfer_est_us", 0.0) / 1000000.0:9.2f}  {pipeline.waits_text(st, 3)!s}"""
            )
        L.append(
            "work = GPU busy minus PP p2p kernels not overlapped by compute; PP exposed time includes both transfer and other delays. A p2p kernel "
            "runs from launch until the peer's matching send/recv completes, so its duration includes waiting for "
            "the peer; xfer-est covers only kernels with known sizes, peers, placement and nominal bandwidth"
        )

    L.append("")
    L.append(
        "== Communication by dimension (mean per profiled rank; exposed = not overlapped by compute) =="
    )
    L.append(
        f"{'dim'!s:<6} {'collectives (count/rank)'!s:<34} {'GB'!s:>7} {'kern s'!s:>8} {'union s'!s:>8} {'exposed s (min-max)'!s:>16} {'busbw GB/s'!s:>9} {'placement'!s:<11} {'vs nom'!s:>7}"
    )
    for row in comm_by_dim(run):
        exposure_text = f"{row['exposed_us'] / 1000000.0:.2f} ({row['exposed_min_us'] / 1000000.0:.2f}-{row['exposed_max_us'] / 1000000.0:.2f})"
        bandwidth_text = (
            f"{row['busbw']:.0f}" if row["busbw"] and row["bw_cov"] >= 0.5 else "n/a"
        )
        nominal_ratio_text = (
            f"{row['vs_nominal']:.2f}"
            if row["vs_nominal"] and row["bw_cov"] >= 0.5
            else "n/a"
        )
        L.append(
            f"{('other' if row['dim'] == 'other_comm' else row['dim'])!s:<6} {trunc(row['colls'], 34)!s:<34} {row['gb']:7.1f} {row['sum_us'] / 1000000.0:8.2f} {row['union_us'] / 1000000.0:8.2f} {exposure_text!s:>16} {(bandwidth_text)!s:>9} {row['placement']!s:<11} {(nominal_ratio_text)!s:>7}"
        )
    L.append(
        "busbw n/a when bytes are known for < 50% of the dimension's kernel time (e.g. coalesced p2p)"
    )
    L.append(
        "busbw uses NCCL factors (all-reduce 2(n-1)/n, all-gather/reduce-scatter/all-to-all (n-1)/n, p2p 1) and "
        "'vs nom' is against nominal NVLink/network per GPU; kernel time includes waiting for peers"
    )

    mc = [
        r
        for r in rs
        if pct(
            r["primary"]["buckets_us"]["memcpy_exposed"],
            r["primary"]["window"]["wall_us"],
        )
        >= 1.0
    ]
    if mc:
        L.append("")
        L.append(
            "== Exposed memcpy by direction (ranks with >= 1% of wall; s exposed / s overlapping compute / GB) =="
        )
        for r in mc[:8]:
            p = r["primary"]
            parts = [
                f"{d} {v['exposed_us'] / 1000000.0:.2f}/{v['overlap_compute_us'] / 1000000.0:.2f}/{v['bytes'] / 1000000000.0:.1f}"
                for d, v in p["memcpy"].items()
                if v["count"] and (v["union_us"] >= 0.001 * p["window"]["wall_us"])
            ]
            L.append(f"  rank {r['coords'].get('rank')!s:<5} {' | '.join(parts)!s}")
        if len(mc) > 8:
            L.append(f"  ... {int(len(mc) - 8):d} more ranks")

    heavy = [
        r
        for r in rs
        if pct(
            r["primary"]["buckets_us"]["host_total"], r["primary"]["window"]["wall_us"]
        )
        >= 5.0
    ]
    L.append("")
    L.append("== Host-side idle by class (ranks with host >= 5% of wall) ==")
    if not heavy:
        mx = max(
            rs,
            key=lambda r: pct(
                r["primary"]["buckets_us"]["host_total"],
                r["primary"]["window"]["wall_us"],
            ),
        )
        L.append(
            f"  none; largest is rank {mx['coords'].get('rank')} at {pct(mx['primary']['buckets_us']['host_total'], mx['primary']['window']['wall_us']):.1f}% of wall"
        )
    for r in heavy[:8]:
        p = r["primary"]
        w = p["window"]["wall_us"]
        cl = sorted(p["host_classes"].items(), key=lambda kv: -kv[1]["us"])
        L.append(
            f"  rank {r['coords'].get('rank')}: host {p['buckets_us']['host_total'] / 1000000.0:.1f} s = {pct(p['buckets_us']['host_total'], w):.1f}% of wall"
        )
        for c, v in cl[:4]:
            if v["us"] < 0.005 * w:
                continue
            fr = v["top_frames"][0]["frame"] if v["top_frames"] else ""
            L.append(
                f"     {HOST_LABELS.get(c, c)!s:<15} {v['us'] / 1000000.0:7.2f} s  {int(v['n_calls']):5d} calls  top: {trunc(fr, 70)!s}"
            )
        mem = p["memory"]
        extra = []
        if mem.get("empty_cache_calls"):
            extra.append(
                f"empty_cache calls {int(mem['empty_cache_calls']):d} ({mem['empty_cache_ms']:.0f} ms)"
            )
        if mem.get("blocking_alloc_ge5ms_n"):
            extra.append(
                f"allocations >= 5 ms: {int(mem['blocking_alloc_ge5ms_n']):d} ({mem['blocking_alloc_ge5ms_ms']:.0f} ms)"
            )
        if extra:
            L.append("     " + "; ".join(extra))
    if len(heavy) > 8:
        L.append(f"  ... {int(len(heavy) - 8):d} more ranks (see `rank R`)")
    L.append("")
    worst = max(rs, key=lambda r: r["primary"]["buckets_us"]["host_total"])
    L.append(
        "drill down: rank {} | gaps {} --top 20 | phases {} | memory {} | comm --dim EP | kernels --class gemm | "
        "stack {} --t0 MS --t1 MS | diff DIR_A DIR_B | --json [--json-full] | --quick".format(
            *tuple([worst["coords"].get("rank")] * 5)
        )
    )
    return "\n".join(L)


def comm_text(run, dim=None):
    L = [
        f"{'rank'!s:<6} {'pp'!s:<5} {'dim'!s:<6} {'collective'!s:<15} {'count'!s:>7} {'GB'!s:>9} {'kern s'!s:>9} {'busbw GB/s'!s:>10} {'placement'!s:<11} {'vs nom'!s:>6}  {'groups'!s}"
    ]
    for r in ok_ranks(run):
        p = r["primary"]
        for d in taxonomy.COMM_DIMS:
            if dim and d.upper() != dim.upper():
                continue
            for ct, v in sorted(
                (p["comm_bw"].get(d) or {}).items(), key=lambda kv: -kv[1]["time_us"]
            ):
                bandwidth_text = f"{v['busbw_gbps']:.0f}" if v["busbw_gbps"] else "n/a"
                nominal_ratio_text = (
                    f"{v['vs_nominal']:.2f}" if v["vs_nominal"] else "n/a"
                )
                L.append(
                    f"{r['coords'].get('rank')!s:<6} {(pp_of(r) or '-')!s:<5} {d!s:<6} {ct!s:<15} {int(v['count']):7d} {v['bytes'] / 1000000000.0:9.2f} {v['time_us'] / 1000000.0:9.2f} {(bandwidth_text)!s:>10} {v['placement']!s:<11} {(nominal_ratio_text)!s:>6}  n={v['group_sizes']!s} {','.join(v['pg_descs'])[:60]!s}{(' inferred:' + ','.join(v['inferred']) if v['inferred'] else '')!s}"
                )
    L.append("")
    L.append("exposure per rank and dim (s): union / exposed / overlapped")
    for r in ok_ranks(run):
        p = r["primary"]
        parts = []
        for d in taxonomy.COMM_DIMS:
            if dim and d.upper() != dim.upper():
                continue
            c = p["comm"][d]
            if c["count"]:
                parts.append(
                    f"{d} {c['union_us'] / 1000000.0:.2f}/{c['exposed_us'] / 1000000.0:.2f}/{c['overlapped_us'] / 1000000.0:.2f}"
                )
        L.append(f"  rank {r['coords'].get('rank')!s:<5} {' | '.join(parts)!s}")
    return "\n".join(L)


def kernels_text(run, cls=None, rank=None, top_n=20):
    L = []
    for r in ok_ranks(run):
        if rank is not None and r["coords"].get("rank") != rank:
            continue
        k = r["primary"]["kernels"]
        if not k.get("count"):
            continue
        L.append(
            f"rank {r['coords'].get('rank')!s}: {int(k['count']):d} kernels, median {k['median_us']:.1f} us, {k['small_lt10us_count_pct']:.1f}% under 10 us"
        )
        L.append(
            f"  {'class'!s:<16} {'count'!s:>7} {'sum s'!s:>9} {'union s'!s:>9} {'median us'!s:>9} {'<10us %'!s:>8}"
        )
        for c, v in sorted(k["by_class"].items(), key=lambda kv: -kv[1]["sum_us"]):
            if cls and c != cls:
                continue
            un = r["primary"]["compute"].get(
                c, r["primary"]["comm"].get(c, r["primary"]["memcpy"].get(c, {}))
            )
            L.append(
                f"  {c!s:<16} {int(v['count']):7d} {v['sum_us'] / 1000000.0:9.2f} {un.get('union_us', 0) / 1000000.0:9.2f} {v['median_us']:9.1f} {v['small_lt10us_count_pct']:8.1f}"
            )
        n = 0
        for t in k["top"]:
            if cls and t["class"] != cls:
                continue
            L.append(
                f"    {t['us'] / 1000.0:8.1f} ms n={int(t['count']):<6d} {t['class']!s:<16} {trunc(t['kernel'], 90)!s}"
            )
            n += 1
            if n >= top_n:
                break
    return "\n".join(L) if L else "no kernels matched"


def _bucket_rows(p):
    b = p["buckets_us"]
    rows = [("compute", b["compute"])]
    for d in taxonomy.COMM_DIMS:
        rows.append(("comm-exposed " + d, p["comm"][d]["exclusive_us"]))
    for d in taxonomy.MEMCPY_DIRS:
        rows.append(("memcpy-exposed " + d, p["memcpy"][d]["exclusive_us"]))
    for c in taxonomy.HOST_CLASSES:
        rows.append(("host " + HOST_LABELS[c], b["host"].get(c, 0.0)))
    rows.append(("unattributed idle", b["unattributed_idle"]))
    rows.append(("fine idle", b["fine_idle"]))
    return rows


def diff_text(runA, runB):
    pairs, how, unmatched_a, unmatched_b = match_ranks(runA, runB)
    L = [f"DIFF  A={runA['dir']}\n      B={runB['dir']}"]
    L.append(
        f"matched {len(pairs)} rank(s) by {how}; unmatched A={unmatched_a} B={unmatched_b}"
    )
    for a, b in pairs:
        pa, pb = a["primary"], b["primary"]
        wa, wb = pa["window"]["wall_us"], pb["window"]["wall_us"]
        L.append("")
        L.append(
            f"{(pp_of(a) or 'role')}: A rank {a['coords'].get('rank')} -> B rank {b['coords'].get('rank')} | wall {wa / 1000000.0:.2f} -> {wb / 1000000.0:.2f} s ({(wb - wa) / 1000000.0:+.2f} s) | busy {pct(pa['gpu_busy_us'], wa):.1f}% -> {pct(pb['gpu_busy_us'], wb):.1f}%"
        )
        ra, rb = _bucket_rows(pa), _bucket_rows(pb)
        for (name, va), (_, vb) in zip(ra, rb, strict=False):
            if max(va, vb) < 0.01 * max(wa, wb):
                continue
            L.append(
                f"   {name!s:<24} {va / 1000000.0:8.2f} -> {vb / 1000000.0:8.2f} s  ({(vb - va) / 1000000.0:+8.2f})   {pct(va, wa):5.1f}% -> {pct(vb, wb):5.1f}% of wall"
            )
    pa_, pb_ = runA.get("pipeline", {}), runB.get("pipeline", {})
    if pa_.get("stages") and pb_.get("stages"):
        L.append("")
        L.append(
            f"pipeline: largest observed non-wait estimate A pp{pa_.get('critical_pp')} -> B pp{pb_.get('critical_pp')}"
        )
    return "\n".join(L)
