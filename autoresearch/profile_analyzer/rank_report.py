# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text views of rank measurements, step phases, idle gaps and host stacks."""

from autoresearch.common.stats import pct

from . import memory, taxonomy
from . import overview as run_overview
from .formatting import HOST_LABELS, pp_of, trunc


def seconds(us):
    return f"{us / 1000000.0:.2f}"


def _share_cols(rs):
    cols = ["compute"]
    for d in taxonomy.COMM_DIMS:
        if any(
            d in (r["primary"].get("kernel_share") or {}).get("rows", {}) for r in rs
        ):
            cols.append(d)
    cols.append("memcpy")
    return cols


def share_table(rs, title=True):
    """Each compute/comm/memcpy bucket as a share of summed GPU activity time and of step wall, side by side."""
    cols = _share_cols(rs)
    L = []
    if title:
        L.append("== Kernel-time share vs step-wall share per rank (kern%/step%) ==")
    L.append(
        f"""{"rank"!s:<6} {"pp"!s:<4} {" ".join(f"{('other' if c == 'other_comm' else c)!s:>13}" for c in cols)!s}"""
    )
    for r in rs[:24]:
        rows = (r["primary"].get("kernel_share") or {}).get("rows", {})
        cells = []
        for c in cols:
            v = rows.get(c)
            kernel_share_text = (
                f"{v['pct_of_gpu_activity_sum']:.1f}/{v['pct_of_step']:.1f}"
                if v
                else "-"
            )
            cells.append(f"{(kernel_share_text)!s:>13}")
        L.append(
            f"{r['coords'].get('rank')!s:<6} {(pp_of(r) or '-')!s:<4} {' '.join(cells)!s}"
        )
    L.append(
        "kern% = share of summed GPU kernel+memcpy durations (overlapping streams counted twice; what v1's "
        "'Communication / Total Kernel' measured); step% = exposed share of step wall (the conserved buckets)"
    )
    return L


def ranks_table(run):
    L = [
        f"{'rank'!s:<6} {'pp'!s:<5} {'coords'!s:<24} {'wall s'!s:>8} {'busy%'!s:>6} {'trace'!s}"
    ]
    for r in run["ranks"]:
        if r.get("error"):
            L.append(f"{r.get('rank', '?')!s:<6} ERROR {r['error']!s}  {r['path']!s}")
            continue
        c = r["coords"]
        cs = _coords_str(c, ("tp", "cp", "dp", "ep"))
        p = r["primary"]
        L.append(
            f"{c.get('rank')!s:<6} {(pp_of(r) or '-')!s:<5} {cs!s:<24} {p['window']['wall_us'] / 1000000.0:8.2f} {pct(p['gpu_busy_us'], p['window']['wall_us']):6.1f} {r['path']!s}"
        )
    return "\n".join(L)


def rank_detail(r, top_n=10):
    if r.get("error"):
        return f"rank {r.get('rank')}: ERROR {r['error']} ({r['path']})"
    p = r["primary"]
    w = p["window"]["wall_us"]
    b = p["buckets_us"]
    L = [
        f"RANK {r['coords'].get('rank')}  {r['path']}  coords {_coords_str(r['coords'])}"
    ]
    L.append(
        f"device {r['device'].get('name')} | step {p['window']['step']} | window {w / 1000000.0:.2f} s ({p['window']['source']}) | driver threads {r['driver_threads']}"
    )
    L.append("")
    L.append("Decomposition of step wall (sums to 100%):")
    L.append(f"  {'bucket'!s:<44} {'s'!s:>9} {'%'!s:>6}")
    L.append(
        f"  {'compute (any compute kernel running)'!s:<44} {seconds(b['compute'])!s:>9} {pct(b['compute'], w):6.1f}"
    )
    for c, v in p["compute"].items():
        if v["exclusive_us"] > 0:
            L.append(
                f"    {c!s:<42} {seconds(v['exclusive_us'])!s:>9} {pct(v['exclusive_us'], w):6.1f}   work(sum) {seconds(v['sum_us'])!s} s, overlap {seconds(max(v['sum_us'] - v['union_us'], 0))!s} s, n={int(v['count']):d}"
            )
    L.append(
        f"  {'communication exposed (no compute running)'!s:<44} {seconds(b['comm_exposed'])!s:>9} {pct(b['comm_exposed'], w):6.1f}"
    )
    for c, v in p["comm"].items():
        if v["count"]:
            L.append(
                f"    {c!s:<42} {seconds(v['exclusive_us'])!s:>9} {pct(v['exclusive_us'], w):6.1f}   own union {seconds(v['union_us'])!s} s: exposed {seconds(v['exposed_us'])!s}, overlapped {seconds(v['overlapped_us'])!s}; n={int(v['count']):d}"
            )
    L.append(
        f"  {'memcpy/memset exposed (no compute/comm)'!s:<44} {seconds(b['memcpy_exposed'])!s:>9} {pct(b['memcpy_exposed'], w):6.1f}"
    )
    for c, v in p["memcpy"].items():
        if v["count"]:
            L.append(
                f"    {c!s:<42} {seconds(v['exclusive_us'])!s:>9} {pct(v['exclusive_us'], w):6.1f}   union {seconds(v['union_us'])!s} s, overlaps compute {seconds(v['overlap_compute_us'])!s} s, {v['bytes'] / 1000000000.0:.2f} GB, n={int(v['count']):d}"
            )
    L.append(
        f"  {'host-side idle (>= 1 ms, host frame active)'!s:<44} {seconds(b['host_total'])!s:>9} {pct(b['host_total'], w):6.1f}"
    )
    for c in taxonomy.HOST_CLASSES:
        v = p["host_classes"].get(c)
        if not v:
            continue
        L.append(
            f"""    {taxonomy.HOST_CLASS_LABEL[c]!s:<42} {seconds(v["us"])!s:>9} {pct(v["us"], w):6.1f}   {int(v["n_calls"]):d} calls; top: {"; ".join(f"{trunc(f['frame'], 60)!s} {f['us'] / 1000.0:.0f} ms x{int(f['n']):d}" for f in v["top_frames"][:2])!s}"""
        )
    L.append(
        f"  {'unattributed idle (>= 1 ms, no host frame)'!s:<44} {seconds(b['unattributed_idle'])!s:>9} {pct(b['unattributed_idle'], w):6.1f}"
    )
    L.append(
        f"  {'fine-grained idle (intervals < 1 ms)'!s:<44} {seconds(b['fine_idle'])!s:>9} {pct(b['fine_idle'], w):6.1f}   {int(p['idle']['fine_n']):d} intervals; host in launch APIs during them {seconds(p['idle']['launch_api_overlap_fine_us'])!s} s"
    )
    c = p["conservation"]
    L.append(
        f"  conservation: sum {seconds(c['sum_us'])} s vs wall {seconds(c['wall_us'])} s, residual {c['residual_us'] / 1000.0:.3f} ms ({c['residual_pct']:.4f}%) {('OK' if c['ok'] else 'VIOLATED')}"
    )
    L.append(
        f"  GPU busy {pct(p['gpu_busy_us'], w):.1f}% | launch-bound signal: GPU idle while host in launch APIs {seconds(p['idle']['launch_api_overlap_idle_us'])} s"
    )
    lg = run_overview.largest(r)
    L.append(
        f"""  largest bucket: {lg["name"]} {lg["pct"]:.1f}% of step{(f" [{lg['note']}]" if lg["note"] else "")} (next: {lg["next_name"]} {lg["next_pct"]:.1f}%)"""
    )
    L.append("")
    L += share_table([r])
    x = p.get("p2p") or {}
    if x.get("kernels"):
        L.append("")
        L.append(
            f"PP p2p: {int(x['kernels']):d} kernels, {x['kernel_us'] / 1000000.0:.2f} s kernel time (exposed {p['comm']['PP']['exposed_us'] / 1000000.0:.2f} s); longest {x.get('max_kernel_us', 0) / 1000000.0:.2f} s, median {x.get('median_kernel_us', 0) / 1000.0:.1f} ms"
        )
        L.append(f"  {x['note']}")
        L.append(
            f"  bytes known for {x.get('bytes_known_kernel_us', 0) / 1000000.0:.2f} s of kernel time ({x.get('bytes', 0) / 1000000000.0:.2f} GB): est. transfer {x.get('transfer_est_us', 0) / 1000000.0:.2f} s, wait {x.get('wait_est_us', 0) / 1000000.0:.2f} s; bytes unknown for {x.get('bytes_unknown_kernel_us', 0) / 1000000.0:.2f} s, transfer/wait split unavailable for {x.get('unestimated_kernel_us', 0) / 1000000.0:.2f} s"
        )
        prk = r["coords"].get("pp_ranks") or []
        for bp in (x.get("by_peer") or [])[:4]:
            who = (
                (f"rank {bp['peer']!s} (pp{int(prk.index(bp['peer'])):d})")
                if bp["peer"] in prk
                else f"rank {bp['peer']}"
            )
            L.append(
                f"  {bp['role']!s:<9} {who!s:<18} {int(bp['n']):4d} kernels {bp['kernel_us'] / 1000000.0:8.2f} s kernel, est. wait {bp['wait_est_us'] / 1000000.0:8.2f} s"
            )
    o = p.get("optimizer") or {}
    if o:
        L.append("")
        L += (
            run_overview.optimizer_lines([r])
            if o.get("cpu_update_frames_present")
            else [
                f"optimizer: no CPU-offload frames; phase {o.get('phase_wall_us', 0) / 1000000.0:.2f} s, GPU optimizer kernels {o.get('gpu_optimizer_kernel_us', 0) / 1000000.0:.2f} s, GPU-idle host optimizer frames {o.get('host_optimizer_us', 0) / 1000000.0:.2f} s"
            ]
        )
    L.append("")
    L.append(phases_text(r, header=False))
    k = p["kernels"]
    if k.get("count"):
        L.append("")
        L.append(
            f"Kernels: {int(k['count']):d}, median {k['median_us']:.1f} us, {k['small_lt10us_count_pct']:.1f}% under 10 us ({k['small_lt10us_time_pct']:.1f}% of kernel time)"
        )
        for t in k["top"][:top_n]:
            L.append(
                f"  {t['us'] / 1000.0:8.1f} ms  n={int(t['count']):<6d} {t['class']!s:<16} {trunc(t['kernel'], 80)!s}"
            )
        if k.get("tflops"):
            for cn, v in k["tflops"].items():
                L.append(
                    f"""  achieved {cn!s}: {v["tflops"]:.0f} TFLOP/s ({(f"{v['vs_dense_bf16_peak'] * 100:.0f}%" if v["vs_dense_bf16_peak"] else "?")!s} of dense BF16 peak) over {int(v["kernels_with_flops"]):d}/{int(v["of_class_kernels"]):d} kernels with FLOPs"""
                )
        else:
            L.append(
                "  achieved TFLOP/s: unknown (no FLOPs recorded for GEMM/attention kernels)"
            )
    L.append("")
    L.append(memory_text(r, None, header=False))
    return "\n".join(L)


def _coords_str(c, axes=("pp", "tp", "cp", "dp", "ep", "etp")):
    return " ".join(
        f"{k}{c[k]}/{c.get(k + '_size')}" for k in axes if c.get(k) is not None
    )


def phases_text(r, header=True):
    p = r["primary"]
    L = []
    if header:
        L.append(f"RANK {r['coords'].get('rank')} phases ({p['window']['step']})")
    L.append(
        f"Phases (host-timeline windows; method: {'; '.join(p['phase_method']) or 'none found'!s}):"
    )
    L.append(
        f"  {'phase'!s:<10} {'wall s'!s:>8} {'compute'!s:>8} {'comm-exp'!s:>9} {'memcpy-x'!s:>9} {'host'!s:>8} {'unattr'!s:>8} {'fine'!s:>7}  top host class"
    )
    for ph in taxonomy.PHASES:
        v = p["phases"].get(ph)
        if not v:
            continue
        host = sum(v["host"].values())
        top = max(v["host"].items(), key=lambda kv: kv[1]) if v["host"] else None
        L.append(
            f"  {ph!s:<10} {v['wall_us'] / 1000000.0:8.2f} {v['compute'] / 1000000.0:8.2f} {v['comm_exposed'] / 1000000.0:9.2f} {v['memcpy_exposed'] / 1000000.0:9.2f} {host / 1000000.0:8.2f} {v['unattributed_idle'] / 1000000.0:8.2f} {v['fine_idle'] / 1000000.0:7.2f}  {(f'{HOST_LABELS.get(top[0], top[0])} {top[1] / 1000000.0:.2f} s' if top and top[1] > 0 else '-')!s}"
        )
    if p.get("microbatches"):
        L.append(f"  microbatches (forward_step frames): {int(p['microbatches']):d}")
    return "\n".join(L)


def memory_text(r, tl=None, header=True):
    m = r["primary"]["memory"]
    L = []
    if header:
        L.append(
            f"RANK {r['coords'].get('rank')} memory ({r['primary']['window']['step']})"
        )
    if m.get("has_memory_events") and m.get("peak_allocated_gib") is not None:
        capacity = (
            f"{m['device_total_gib']:.1f} GiB"
            if m.get("device_total_gib")
            else "unknown"
        )
        L.append(
            f"Memory: peak allocated {m['peak_allocated_gib']:.2f} GiB at +{m['peak_allocated_t_ms']:.0f} ms ({m['peak_allocated_phase']}); peak reserved {m['peak_reserved_gib']:.2f} GiB at +{m['peak_reserved_t_ms']:.0f} ms ({m['peak_reserved_phase']}); device {capacity}"
        )
        if m.get("allocator_unreserved_gib") is not None:
            L.append(
                f"  {memory.UNRESERVED_LABEL}: {m['allocator_unreserved_gib']:.2f} GiB"
            )
    else:
        L.append(
            "Memory: no [memory] samples on the selected device in this window (profile_memory=True / SLIME_PROFILE_MEMORY=1)"
        )
    L.append(
        f"""  churn: empty_cache calls {int(m["empty_cache_calls"]):d} ({m["empty_cache_ms"]:.0f} ms); allocations >= 5 ms {int(m["blocking_alloc_ge5ms_n"]):d} ({m["blocking_alloc_ge5ms_ms"]:.0f} ms); allocator API: {", ".join((f"{k!s} n={int(v['count']):d}" for k, v in list(m["allocator_api"].items())[:4])) or "none recorded"!s}"""
    )
    mm = r["primary"].get("memory_mgmt")
    if mm:
        L.append(
            f"""  memory management (host-side cleanup, whether or not the GPU idles): {mm["host_s"]:.2f} s = {mm["pct_of_step"]:.1f}% of step, GPU idle {mm["gpu_idle_s"]:.2f} s, {int(mm["calls"]):d} calls; {", ".join((f"{k!s} {v['s']:.2f} s x{int(v['calls']):d}" for k, v in mm["by_kind"].items())) or "none"!s}; longest {", ".join(f"{x:.2f}" for x in mm["longest_calls_s"][:3]) or "-"!s} s; called from: {", ".join(f"{trunc(c['frame'], 70)!s} x{int(c['calls']):d}" for c in mm["callers"]) or "-"!s}"""
        )
    if tl:
        L.append("  timeline (max per bin, GiB):  t(ms)   alloc  reserved")
        for x in tl:
            if x["max_alloc_gib"] is None:
                continue
            L.append(
                f"                              {x['t_ms']:7.0f}  {x['max_alloc_gib']:6.2f}  {x['max_reserved_gib']:6.2f}"
            )
    return "\n".join(L)


def gaps_text(r, top=20):
    p = r["primary"]
    L = [
        f"RANK {r['coords'].get('rank')} largest GPU-idle intervals (>= 1 ms) in {p['window']['step']}; t = ms from step start"
    ]
    L.append(
        f"  {'t ms'!s:>9} {'dur ms'!s:>9} {'class'!s:<15} {'attr%'!s:>6}  deciding frame | innermost frame | outer->inner chain"
    )
    for g in p["gaps_top"][:top]:
        chain = " > ".join(trunc(x, 40) for x in reversed(g.get("chain", [])[:5]))
        L.append(
            f"  {g['t_ms']:9.1f} {g['dur_ms']:9.2f} {HOST_LABELS.get(g.get('class'), g.get('class', '?'))!s:<15} {g.get('attributed_pct', 0):6.0f}  {trunc(g.get('decided_by', '-'), 50)!s} | {trunc(g.get('innermost', '-'), 50)!s} | {chain!s}"
        )
    L.append(
        f"  coarse idle: {int(p['idle']['coarse_n']):d} intervals, {p['idle']['coarse_us'] / 1000000.0:.2f} s; fine idle: {int(p['idle']['fine_n']):d} intervals, {p['idle']['fine_us'] / 1000000.0:.2f} s"
    )
    return "\n".join(L)


def stack_text(r, rank_obj, t0_ms, t1_ms, max_lines=80):
    """Host frames on kernel-launching threads around [t0, t1] (ms from step start).

    Frames enclosing the whole window are collapsed into one context line; the rest are depth-indented."""
    p = r["primary"]
    base = p["window"]["t0"]
    t0, t1 = base + t0_ms * 1e3, base + t1_ms * 1e3
    a = rank_obj.a

    def nm(i):
        return rank_obj.hnames[int(a["h_name"][i])]

    L = [
        f"RANK {r['coords'].get('rank')} host frames overlapping +{t0_ms:.1f}..+{t1_ms:.1f} ms ({p['window']['step']}); columns: start ms, dur ms, frame"
    ]
    for tid in rank_obj.driver_tids:
        idx = rank_obj.thread_frames(tid)
        s = rank_obj.h_start[idx]
        e = rank_obj.h_end[idx]
        sel = idx[(s < t1) & (e > t0)]
        enc = [
            i
            for i in sel.tolist()
            if rank_obj.h_start[i] <= t0 and rank_obj.h_end[i] >= t1
        ]
        inner = [
            i
            for i in sel.tolist()
            if not (rank_obj.h_start[i] <= t0 and rank_obj.h_end[i] >= t1)
        ]
        L.append(
            f"thread {tid!s} ({r.get('thread_names', {}).get(str(tid), '?')!s}): {int(len(enc)):d} enclosing frames, {int(len(inner)):d} inside/partial"
        )
        if enc:
            L.append(
                "  enclosing (outer->inner, last 8): "
                + " > ".join(trunc(nm(i), 60) for i in enc[-8:])
            )
        stack = []
        n = 0
        for i in inner:
            while stack and rank_obj.h_end[stack[-1]] <= rank_obj.h_start[i]:
                stack.pop()
            depth = len(stack)
            stack.append(i)
            if n < max_lines:
                L.append(
                    f"  {(rank_obj.h_start[i] - base) / 1000.0:+10.2f} {a['h_dur'][i] / 1000.0:9.2f} {'  ' * min(depth, 12)}{trunc(nm(i), 110)}"
                )
            n += 1
        if n > max_lines:
            L.append(f"  ... {int(n - max_lines):d} more frames (narrow the window)")
    g = rank_obj.g_sel
    m = (rank_obj.g_start[g] < t1) & (rank_obj.g_end[g] > t0)
    L.append(f"GPU activities overlapping the window: {int(int(m.sum())):d}")
    return "\n".join(L)
