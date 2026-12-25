# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attribute coarse idle intervals to nested frames on GPU driver threads."""

import numpy as np

from . import intervals, step_phases, taxonomy

CONTEXT_SLACK_US = 1000.0  # a frame within min(1 ms, 0.1% of wall) of both window edges is step-level context


def attribute(rank, coarse, psets, phase_order, t0, t1, limit):
    """Resolve overlapping threads by shortest active frame and retain the largest gaps."""
    a = rank.a
    out = {
        "class_us": {},
        "classes": {},
        "unattributed_us": 0.0,
        "gaps_top": [],
        "phase_class_us": {},
    }
    if coarse[0].size == 0:
        return out
    gap_s, gap_e = coarse
    thread_segs = []
    frame_cls, frame_dec, frame_par = {}, {}, {}
    for tid in rank.driver_tids:
        idx = rank.thread_frames(tid)
        if idx.size == 0:
            continue
        s = rank.h_start[idx]
        e = rank.h_end[idx]
        k = np.searchsorted(gap_e, s, side="right")
        ok = k < gap_s.size
        ov = np.zeros(idx.size, dtype=bool)
        ov[ok] = gap_s[k[ok]] < e[ok]
        fr = idx[ov]
        # frames spanning the whole window (ProfilerStep, worker main loops) name nothing: not attribution
        slack = min(CONTEXT_SLACK_US, 0.001 * (t1 - t0))
        ctx = (rank.h_start[fr] <= t0 + slack) & (rank.h_end[fr] >= t1 - slack)
        ctx |= rank.step_name_mask[a["h_name"][fr]]
        fr = fr[~ctx]
        if fr.size == 0:
            continue
        segs = _sweep(rank, fr, frame_cls, frame_dec, frame_par)
        if segs[0].size:
            thread_segs.append(segs)
    # elementary pieces within coarse gaps
    bounds = [gap_s, gap_e]
    for starts, ends, _ in thread_segs:
        bounds.extend((starts, ends))
    lo, hi, ph = step_phases.partition(bounds, psets, phase_order, t0, t1)
    inside = intervals.segment_active(coarse, lo, hi)
    lo, hi, ph = lo[inside], hi[inside], ph[inside]
    best = np.full(lo.size, -1, dtype=np.int64)
    bestdur = np.full(lo.size, np.inf)
    for ss, se, sf in thread_segs:
        k = np.searchsorted(ss, lo, side="right") - 1
        ok = k >= 0
        kk = np.where(ok, k, 0)
        hit = ok & (se[kk] >= hi)
        f = np.where(hit, sf[kk], -1)
        d = np.where(f >= 0, a["h_dur"][np.maximum(f, 0)], np.inf)
        better = d < bestdur
        best[better] = f[better]
        bestdur[better] = d[better]
    plen = hi - lo
    # per-piece class and deciding frame
    cls = np.full(lo.size, -1, dtype=np.int16)
    dec = np.full(lo.size, -1, dtype=np.int64)
    has = best >= 0
    if has.any():
        cls[has] = [frame_cls[int(f)] for f in best[has]]
        dec[has] = [frame_dec[int(f)] for f in best[has]]
    out["unattributed_us"] = float(plen[~has].sum())
    classes = {}
    for ci, cname in enumerate(taxonomy.HOST_CLASSES):
        m = cls == ci
        if not m.any():
            continue
        t = float(plen[m].sum())
        out["class_us"][cname] = t
        dd = dec[m]
        durations = plen[m]
        ud, inv = np.unique(dd, return_inverse=True)
        tt = np.bincount(inv, weights=durations)
        names = {}
        for j, f in enumerate(ud):
            nm = rank.hnames[int(a["h_name"][f])]
            r = names.setdefault(nm, [0.0, 0])
            r[0] += tt[j]
            r[1] += 1
        top = sorted(names.items(), key=lambda kv: -kv[1][0])[:5]
        classes[cname] = {
            "us": t,
            "n_calls": int(ud.size),
            "top_frames": [{"frame": nm, "us": v[0], "n": v[1]} for nm, v in top],
        }
    out["classes"] = classes
    # per-phase split of host time
    for pi, p in enumerate(taxonomy.PHASES):
        m = ph == pi
        if not m.any():
            continue
        d = {}
        for ci, cname in enumerate(taxonomy.HOST_CLASSES):
            mm = m & (cls == ci)
            if mm.any():
                d[cname] = float(plen[mm].sum())
        d["_unattributed"] = float(plen[m & ~has].sum())
        out["phase_class_us"][p] = d
    # largest gaps with their dominant frame
    order = np.argsort(-(gap_e - gap_s))[:limit]
    gi_of_piece = np.searchsorted(gap_s, lo, side="right") - 1
    gaps_top = []
    for g in order:
        m = gi_of_piece == g
        rec = {"t_ms": (gap_s[g] - t0) / 1e3, "dur_ms": (gap_e[g] - gap_s[g]) / 1e3}
        if m.any():
            durations = plen[m]
            bb = best[m]
            cc = cls[m]
            j = int(np.argmax(durations))
            rec["attributed_pct"] = float(
                durations[bb >= 0].sum() / durations.sum() * 100
            )
            # class with most time in this gap
            ct = {}
            for x, y in zip(cc, durations, strict=False):
                ct[int(x)] = ct.get(int(x), 0.0) + y
            top_c = max(ct.items(), key=lambda kv: kv[1])[0]
            rec["class"] = (
                taxonomy.HOST_CLASSES[top_c] if top_c >= 0 else "unattributed"
            )
            f = int(bb[j])
            if f >= 0:
                rec["innermost"] = rank.hnames[int(a["h_name"][f])]
                rec["decided_by"] = rank.hnames[int(a["h_name"][frame_dec[f]])]
                chain = []
                x = f
                while x >= 0 and len(chain) < 8:
                    chain.append(rank.hnames[int(a["h_name"][x])])
                    x = frame_par.get(x, -1)
                rec["chain"] = chain
                rec["tid"] = int(a["h_tid"][f])
        gaps_top.append(rec)
    out["gaps_top"] = gaps_top
    return out


def _sweep(rank, fr, frame_cls, frame_dec, frame_par):
    """Innermost-frame segmentation of one thread's (sorted, possibly nested) frames."""
    hs = rank.h_start
    he = rank.h_end
    hname = rank.a["h_name"]
    pri = rank.h_class_by_name
    npri = len(taxonomy.HOST_CLASSES)
    other = taxonomy.HOST_CLASSES.index("python_other")
    seg_s, seg_e, seg_f = [], [], []
    stack = []  # (end, idx)
    cur = -np.inf
    for i in fr.tolist():
        s = hs[i]
        e = he[i]
        while stack and stack[-1][0] <= s:
            end, top = stack.pop()
            if end > cur:
                seg_s.append(max(cur, hs[top]))
                seg_e.append(end)
                seg_f.append(top)
                cur = end
        if stack:
            pe, par = stack[-1]
            if s > cur:
                seg_s.append(max(cur, hs[par]))
                seg_e.append(s)
                seg_f.append(par)
            if e > pe:
                e = pe
            frame_par[i] = par
            pc = frame_cls[par]
            pd = frame_dec[par]
        else:
            frame_par[i] = -1
            pc, pd = npri, -1
        cur = max(cur, s)
        own = int(pri[hname[i]])
        if own < pc:
            frame_cls[i] = own
            frame_dec[i] = i
        else:
            frame_cls[i] = pc
            frame_dec[i] = pd
        stack.append((e, i))
    while stack:
        end, top = stack.pop()
        if end > cur:
            seg_s.append(max(cur, hs[top]))
            seg_e.append(end)
            seg_f.append(top)
            cur = end
    # frames with no classified ancestor are "python other", decided by the innermost frame
    for i in fr.tolist():
        if frame_cls[i] >= npri:
            frame_cls[i] = other
            frame_dec[i] = i
    return (
        np.array(seg_s, dtype=np.float64),
        np.array(seg_e, dtype=np.float64),
        np.array(seg_f, dtype=np.int64),
    )
