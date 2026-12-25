# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-rank step-time decomposition with a conservation invariant.

wall = compute + comm_exposed + memcpy_exposed + sum(host idle classes) + unattributed_idle + fine_idle
"""

import numpy as np

from autoresearch.profile_analyzer import comm as communication
from autoresearch.profile_analyzer import intervals, memory, taxonomy

from . import host_idle, step_phases
from .gpu_activity import CAT_IDX, CATS, MEMCPY_IDS, WindowActivity
from .legacy_metrics import v1_compat as v1_compat

ANALYSIS_VERSION = 12
MIN_GAP_US = 1000.0  # idle intervals shorter than this are "fine-grained idle"
SMALL_KERNEL_US = 10.0
MIN_TOP_KERNELS = 30
TOP_GAPS_KEPT = 100
CONSERVATION_TOL = 1e-3  # 0.1 %


# host-frame names that indicate an optimizer whose update runs on the CPU (matched lowercased, anywhere)
OFFLOAD_KEYS = (
    "cpu_offloading",
    "hybriddeviceoptimizer",
    "hybrid_optimizer",
    "cpu_adam",
    "cpuadam",
    "offload_optimizer",
    "optimizer_offload",
)
OPT_UPDATE_KEYS = ("adam", "sgd", "lamb", "adagrad", "rmsprop")
ADAM_STATE_BYTES_PER_PARAM = 12  # fp32 master weight + exp_avg + exp_avg_sq


class Rank:
    """Arrays of one rank prepared for window analysis."""

    def __init__(self, meta, arr, opts=None):
        self.meta = meta
        self.a = arr
        self.opts = opts or {}
        a = arr
        self.rank = meta.get("dist", {}).get("rank")
        self.hnames = meta["host_names"]
        self.knames = meta["kernel_names"]
        # main device: the one that runs most kernels
        dev = a["g_dev"]
        if dev.size:
            vals, cnt = np.unique(dev, return_counts=True)
            self.device = int(vals[np.argmax(cnt)])
            self.other_device_events = int(dev.size - cnt.max())
        else:
            self.device, self.other_device_events = 0, 0
        on = dev == self.device
        self.g_sel = np.flatnonzero(on)
        self.g_start = a["g_ts"]
        self.g_end = a["g_ts"] + a["g_dur"]
        # host frame arrays
        self.h_start = a["h_ts"]
        self.h_end = a["h_ts"] + a["h_dur"]
        self.h_class_by_name = (
            np.array(
                [taxonomy.host_priority(taxonomy.host_class(n)) for n in self.hnames],
                dtype=np.int16,
            )
            if self.hnames
            else np.zeros(0, dtype=np.int16)
        )
        self.h_phase_by_name = [taxonomy.phase_kind(n, None) for n in self.hnames]
        self.step_name_mask = (
            np.array([n.startswith("ProfilerStep#") for n in self.hnames], dtype=bool)
            if self.hnames
            else np.zeros(0, dtype=bool)
        )
        self.driver_tids = self._driver_threads()
        self._thread_index = {}
        self._classify_gpu()
        self.p2p = communication.p2p_match(meta, arr, self.comm)
        low = [n.lower() for n in self.hnames]
        self.offload_name_mask = (
            np.array([any(k in x for k in OFFLOAD_KEYS) for x in low], dtype=bool)
            if low
            else np.zeros(0, bool)
        )
        self.opt_update_mask = (
            np.array(
                [
                    x.startswith("aten::") and any(k in x for k in OPT_UPDATE_KEYS)
                    for x in low
                ],
                dtype=bool,
            )
            if low
            else np.zeros(0, bool)
        )

    # ---------- threads / frames ----------
    def _driver_threads(self):
        lt = self.a["l_tid"]
        if lt.size == 0:
            ht = self.a["h_tid"]
            if ht.size == 0:
                return []
            vals, cnt = np.unique(ht, return_counts=True)
            return [int(vals[np.argmax(cnt)])]
        vals, cnt = np.unique(lt, return_counts=True)
        keep = cnt >= max(1, int(0.001 * lt.size))
        return [int(v) for v in vals[keep]]

    def thread_frames(self, tid):
        """Frame indices on a thread sorted by (start, -dur)."""
        idx = self._thread_index.get(tid)
        if idx is None:
            sel = np.flatnonzero(self.a["h_tid"] == tid)
            order = np.lexsort((-self.a["h_dur"][sel], self.h_start[sel]))
            idx = sel[order]
            self._thread_index[tid] = idx
        return idx

    def frames_at(self, tid, t):
        idx = self.thread_frames(tid)
        if idx.size == 0:
            return []
        k = np.searchsorted(self.h_start[idx], t, side="right")
        cand = idx[:k]
        m = self.h_end[cand] >= t
        return [self.hnames[int(self.a["h_name"][i])] for i in cand[m]]

    def outermost_frames(self, name_mask, t0, t1):
        """Indices of frames whose name matches, dropping ones nested in an earlier match on the same thread."""
        a = self.a
        if not name_mask.any():
            return np.zeros(0, dtype=np.int64)
        sel = np.flatnonzero(
            name_mask[a["h_name"]] & (self.h_start < t1) & (self.h_end > t0)
        )
        if sel.size == 0:
            return sel
        keep = []
        for tid in np.unique(a["h_tid"][sel]):
            ss = sel[a["h_tid"][sel] == tid]
            ss = ss[np.lexsort((-a["h_dur"][ss], self.h_start[ss]))]
            run_end = -np.inf
            for i in ss.tolist():
                if self.h_start[i] >= run_end:
                    keep.append(i)
                    run_end = self.h_end[i]
                else:
                    run_end = max(run_end, self.h_end[i])
        return np.array(sorted(keep), dtype=np.int64)

    def frame_union(self, pred_name_mask, tids=None):
        """Per-thread unions of frames whose name satisfies a boolean mask over name ids."""
        out = {}
        if not pred_name_mask.any():
            return out
        sel = np.flatnonzero(pred_name_mask[self.a["h_name"]])
        if sel.size == 0:
            return out
        tid = self.a["h_tid"][sel]
        for t in np.unique(tid):
            ss = sel[tid == t]
            out[int(t)] = intervals.union(self.h_start[ss], self.h_end[ss])
        return out

    def launched_in(self, unions, gidx):
        """Mask over gidx: GPU activity launched from inside a frame of the per-thread unions."""
        res = np.zeros(gidx.size, dtype=bool)
        if not unions or gidx.size == 0:
            return res
        lt = self.a["g_launch_tid"][gidx]
        lts = self.a["g_launch_ts"][gidx]
        for t, u in unions.items():
            m = lt == t
            if m.any():
                res[m] = intervals.contains_points(u, lts[m])
        return res

    # ---------- GPU categories ----------
    def _classify_gpu(self):
        a = self.a
        n = a["g_ts"].size
        cat = np.full(n, -1, dtype=np.int16)
        kind = a["g_kind"]
        names = a["g_name"]
        # per-name compute class
        kc = []
        comm_name = []
        for nm in self.knames:
            nl = nm.lower()
            comm_name.append(taxonomy.is_comm_kernel(nl))
            kc.append(CAT_IDX[taxonomy.compute_class(nl)])
        kc = np.array(kc, dtype=np.int16) if kc else np.zeros(0, dtype=np.int16)
        comm_name = (
            np.array(comm_name, dtype=bool) if comm_name else np.zeros(0, dtype=bool)
        )
        is_k = kind == 0
        if n:
            cat[is_k] = kc[names[is_k]]
        # memcpy / memset
        for i in np.flatnonzero(~is_k):
            cat[i] = CAT_IDX[
                taxonomy.memcpy_dir(self.knames[int(names[i])], kind[i] == 2)
            ]
        # launch-context refinements
        hn = self.hnames
        grouped = (
            np.array([("grouped" in x.lower()) for x in hn], dtype=bool)
            if hn
            else np.zeros(0, bool)
        )
        optm = (
            np.array(
                [
                    (self.h_phase_by_name[i] == "optimizer")
                    or (taxonomy.host_class(hn[i]) == "optimizer_cpu_step")
                    for i in range(len(hn))
                ],
                dtype=bool,
            )
            if hn
            else np.zeros(0, bool)
        )
        self.grouped_unions = self.frame_union(grouped)
        self.optimizer_unions = self.frame_union(optm)
        gemm_i = np.flatnonzero(cat == CAT_IDX["gemm"])
        if gemm_i.size:
            m = self.launched_in(self.grouped_unions, gemm_i)
            cat[gemm_i[m]] = CAT_IDX["grouped_gemm"]
        oth = np.flatnonzero(
            np.isin(cat, [CAT_IDX["elementwise_norm"], CAT_IDX["other_compute"]])
        )
        if oth.size:
            m = self.launched_in(self.optimizer_unions, oth)
            cat[oth[m]] = CAT_IDX["optimizer"]
        # communication kernels
        cidx = a["c_idx"]
        self.comm = communication.comm_records(self.meta, a, self.frames_at, self.opts)
        if cidx.size:
            dims = np.array(
                [CAT_IDX.get(d, CAT_IDX["other_comm"]) for d in self.comm["dim"]],
                dtype=np.int16,
            )
            cat[cidx] = dims
        # any remaining comm-named kernels without a record (should not happen)
        if n:
            stray = is_k & comm_name[names] & ~np.isin(np.arange(n), cidx)
            cat[stray] = CAT_IDX["other_comm"]
        self.g_cat = cat
        self.comm_pos = {int(g): j for j, g in enumerate(cidx)}

    # ---------- windows ----------
    def windows(self):
        out = []
        for s in self.meta["steps"]:
            out.append(
                {
                    "step": s["name"],
                    "t0": float(s["ts"]),
                    "t1": float(s["ts"] + s["dur"]),
                    "source": "ProfilerStep annotation",
                }
            )
        if not out:
            sel = self.g_sel
            if sel.size:
                out.append(
                    {
                        "step": "(no ProfilerStep)",
                        "t0": float(self.g_start[sel].min()),
                        "t1": float(self.g_end[sel].max()),
                        "source": "GPU active span (no step annotation)",
                    }
                )
        return out

    # ---------- phases ----------
    def phase_sets(self, t0, t1):
        """Interval sets for forward/backward/recompute/optimizer inside [t0, t1], and the method used."""
        a = self.a
        hn = a["h_name"]
        kinds = self.h_phase_by_name
        sel = np.flatnonzero((self.h_start < t1) & (self.h_end > t0))
        by = {"forward": [], "backward": [], "recompute_frame": [], "optimizer": []}
        for i in sel:
            k = kinds[int(hn[i])]
            if k is not None:
                by[k].append(i)
        return step_phases.infer(self, by, sel, t0, t1)

    # ---------- the decomposition ----------
    def analyze_window(self, w, *, dependencies=None):
        t0, t1 = w["t0"], w["t1"]
        wall = t1 - t0
        a = self.a
        sel = self.g_sel
        sel = sel[
            (self.g_start[sel] < t1)
            & (self.g_end[sel] > t0)
            & (self.g_cat[sel] >= 0)
            & (self.g_end[sel] > self.g_start[sel])
        ]
        gs = np.maximum(self.g_start[sel], t0)
        ge = np.minimum(self.g_end[sel], t1)
        complete = (self.g_start[sel] >= t0) & (self.g_end[sel] <= t1)
        gcat = self.g_cat[sel]
        psets, pmethod, n_micro = self.phase_sets(t0, t1)
        phase_order = step_phases.PRIORITY
        activity = WindowActivity(gs, ge, gcat, psets, t0, t1)
        res = {
            "window": {
                "step": w["step"],
                "source": w["source"],
                "t0": t0,
                "t1": t1,
                "wall_us": wall,
            }
        }
        compute, comm, memcpy = activity.breakdown(a["g_bytes"], sel, complete)
        compute_us = activity.compute_us
        comm_exp_us = activity.comm_us
        memcpy_exp_us = activity.memcpy_us

        # ---- idle ----
        gaps = intervals.runs(~activity.busy, activity.lo, activity.hi)
        glen = gaps[1] - gaps[0]
        fine_m = glen < MIN_GAP_US
        fine = (gaps[0][fine_m], gaps[1][fine_m])
        coarse = (gaps[0][~fine_m], gaps[1][~fine_m])
        fine_us = float(glen[fine_m].sum())
        att = self.attribute(coarse, psets, phase_order, t0, t1)
        host_us = {c: att["class_us"].get(c, 0.0) for c in taxonomy.HOST_CLASSES}
        unattr_us = att["unattributed_us"]
        # launch-API signal (host inside launch calls while the GPU is idle)
        launch_u = self.launch_union(t0, t1)
        launch_idle = intervals.overlap_total(gaps, launch_u)
        launch_fine = intervals.overlap_total(fine, launch_u)

        total = (
            compute_us
            + comm_exp_us
            + memcpy_exp_us
            + sum(host_us.values())
            + unattr_us
            + fine_us
        )
        residual = total - wall
        # independent cross-check: busy from a plain union of all GPU intervals (not the segmentation)
        busy_ind = intervals.total(intervals.union(gs, ge))
        res_busy = (compute_us + comm_exp_us + memcpy_exp_us) - busy_ind
        res_idle = (sum(host_us.values()) + unattr_us + fine_us) - (wall - busy_ind)
        if dependencies is not None:
            res["critical_path"] = dependencies.longest_chain(
                sel, gs, ge, gcat, activity, t0, t1
            )
        res["buckets_us"] = {
            "compute": compute_us,
            "comm_exposed": comm_exp_us,
            "memcpy_exposed": memcpy_exp_us,
            "host": host_us,
            "host_total": float(sum(host_us.values())),
            "unattributed_idle": unattr_us,
            "fine_idle": fine_us,
        }
        worst = max(abs(residual), abs(res_busy), abs(res_idle))
        res["conservation"] = {
            "sum_us": total,
            "wall_us": wall,
            "residual_us": residual,
            "busy_crosscheck_residual_us": res_busy,
            "idle_crosscheck_residual_us": res_idle,
            "residual_pct": (worst / wall * 100.0) if wall > 0 else 0.0,
            "ok": bool(worst <= CONSERVATION_TOL * max(wall, 1e-9)),
        }
        res["gpu_busy_us"] = float(activity.lengths[activity.busy].sum())
        res["gpu_idle_us"] = float(glen.sum())
        res["compute"] = compute
        res["comm"] = comm
        res["memcpy"] = memcpy
        res["host_classes"] = att["classes"]
        res["idle"] = {
            "coarse_us": float((coarse[1] - coarse[0]).sum()),
            "coarse_n": int(coarse[0].size),
            "fine_us": fine_us,
            "fine_n": int(fine[0].size),
            "launch_api_overlap_idle_us": launch_idle,
            "launch_api_overlap_fine_us": launch_fine,
            "min_gap_us": MIN_GAP_US,
        }
        res["gaps_top"] = att["gaps_top"]

        # ---- phases ----
        res["phases"] = activity.phase_breakdown(fine, att["phase_class_us"])
        res["phase_method"] = pmethod
        res["microbatches"] = n_micro

        # ---- kernels / comm detail / memory ----
        res["kernels"] = self.kernel_stats(
            sel, gs, ge, gcat, complete, top_n=int(self.opts.get("top_n", 20))
        )
        res["comm_bw"], cdur, clipped = self.comm_detail(sel, gs, ge, complete)
        res["p2p"] = (
            communication.p2p_window(
                self.comm,
                self.p2p,
                cdur,
                self.rank,
                self.meta["device"]["name"],
                self.opts,
                clipped=clipped,
            )
            if cdur is not None
            else {"kernels": 0, "kernel_us": 0.0}
        )
        res["memory"] = memory.summary(self, t0, t1, psets, phase_order)
        res["memory_mgmt"] = memory.cleanup_window(self, t0, t1, gaps)
        res["kernel_share"] = activity.kernel_share(wall)
        res["optimizer"] = self.optimizer_context(
            t0, t1, psets, sel, gs, ge, gcat, compute, host_us
        )
        return res

    def optimizer_context(self, t0, t1, psets, sel, gs, ge, gcat, compute, host_us):
        """Facts bearing on the optimizer's cost: where the update runs, its time, copies, state size."""
        a = self.a
        out = {}
        ind = {}
        if self.offload_name_mask.any():
            m = np.flatnonzero(
                self.offload_name_mask[a["h_name"]]
                & (self.h_start < t1)
                & (self.h_end > t0)
            )
            for i in m.tolist():
                nm = self.hnames[int(a["h_name"][i])]
                ind[nm] = ind.get(nm, 0) + 1
        out["offload_indicators"] = [
            {"frame": k, "n": v}
            for k, v in sorted(ind.items(), key=lambda kv: -kv[1])[:4]
        ]
        out["cpu_update_frames_present"] = bool(ind)
        ops = psets.get("optimizer", intervals.EMPTY)
        out["phase_wall_us"] = intervals.total(ops)
        out["host_optimizer_us"] = float(host_us.get("optimizer_cpu_step", 0.0))
        out["gpu_optimizer_kernel_us"] = float(compute["optimizer"]["sum_us"])
        upd = self.outermost_frames(self.opt_update_mask, t0, t1)
        if upd.size:
            names = {}
            for i in upd.tolist():
                nm = self.hnames[int(a["h_name"][i])]
                x = names.setdefault(nm, [0, 0.0])
                x[0] += 1
                x[1] += float(a["h_dur"][i])
            out["update_ops_host"] = [
                {"op": k, "n": v[0], "host_us": v[1]}
                for k, v in sorted(names.items(), key=lambda kv: -kv[1][1])[:3]
            ]
        else:
            out["update_ops_host"] = []
        cp = {}
        if ops[0].size:
            mc = np.isin(gcat, MEMCPY_IDS)
            idx = np.flatnonzero(mc)
            if idx.size:
                inside = intervals.contains_points(ops, gs[idx])
                for i in idx[inside].tolist():
                    d = CATS[int(gcat[i])]
                    x = cp.setdefault(d, {"n": 0, "us": 0.0, "bytes": 0.0})
                    x["n"] += 1
                    x["us"] += float(ge[i] - gs[i])
                    gi = sel[i]
                    if gs[i] == self.g_start[gi] and ge[i] == self.g_end[gi]:
                        x["bytes"] += float(a["g_bytes"][gi])
        out["copies_in_phase"] = cp
        est = communication.optimizer_shard_estimate(self.meta, a, t0, t1)
        if est:
            est["state_bytes_est"] = est["params_in_shard"] * ADAM_STATE_BYTES_PER_PARAM
            est["state_assumption"] = (
                f"Adam-style state: fp32 master weight + 2 fp32 moments = {int(ADAM_STATE_BYTES_PER_PARAM):d} B/param; estimate"
            )
        out["shard_estimate"] = est
        return out

    def launch_union(self, t0, t1):
        a = self.a
        m = (
            (a["l_ts"] < t1)
            & (a["l_ts"] + a["l_dur"] > t0)
            & np.isin(a["l_tid"], self.driver_tids)
        )
        return intervals.clip(
            intervals.union(a["l_ts"][m], a["l_ts"][m] + a["l_dur"][m]), t0, t1
        )

    # ---------- idle attribution ----------
    def attribute(self, coarse, psets, phase_order, t0, t1):
        """Split each coarse idle interval among the innermost host frames active at each instant.

        Across driver threads, the innermost frame with the shortest duration wins; the class is the
        highest-priority class on that frame's ancestor chain.
        """
        return host_idle.attribute(
            self,
            coarse,
            psets,
            phase_order,
            t0,
            t1,
            self.opts.get("gap_limit", TOP_GAPS_KEPT),
        )

    # ---------- kernel stats ----------
    def kernel_stats(self, sel, gs, ge, gcat, complete, top_n=20):
        a = self.a
        k = a["g_kind"][sel] == 0
        dur = (ge - gs)[k]
        names = a["g_name"][sel][k]
        cats = gcat[k]
        out = {"count": int(k.sum())}
        if dur.size == 0:
            return out
        out["median_us"] = float(np.median(dur))
        small = dur < SMALL_KERNEL_US
        out["small_lt10us_count_pct"] = float(small.mean() * 100)
        out["small_lt10us_time_pct"] = float(
            dur[small].sum() / max(dur.sum(), 1e-9) * 100
        )
        by = {}
        for c in np.unique(cats):
            m = cats == c
            d = dur[m]
            by[CATS[c]] = {
                "count": int(m.sum()),
                "sum_us": float(d.sum()),
                "median_us": float(np.median(d)),
                "small_lt10us_count_pct": float((d < SMALL_KERNEL_US).mean() * 100),
            }
        out["by_class"] = by
        # top kernels by total time
        tot = np.bincount(names, weights=dur, minlength=len(self.knames))
        cnt = np.bincount(names, minlength=len(self.knames))
        order = np.argsort(-tot)[: max(top_n, MIN_TOP_KERNELS)]
        cat_of = {}
        for n_, c_ in zip(names, cats, strict=False):
            cat_of.setdefault(int(n_), int(c_))
        out["top"] = [
            {
                "kernel": self.knames[i],
                "class": CATS[cat_of.get(int(i), 0)],
                "us": float(tot[i]),
                "count": int(cnt[i]),
            }
            for i in order
            if tot[i] > 0
        ]
        # achieved TFLOP/s where FLOPs were recorded
        fl = a["g_flops"][sel][k]
        tf = {}
        for cname in ("gemm", "grouped_gemm", "attention"):
            m = (cats == CAT_IDX[cname]) & np.isfinite(fl) & complete[k]
            if m.any() and dur[m].sum() > 0:
                v = fl[m].sum() / (dur[m].sum() * 1e-6) / 1e12
                peak = self.opts.get("peak_tflops") or taxonomy.lookup(
                    taxonomy.PEAK_BF16_TFLOPS, self.meta["device"]["name"]
                )
                tf[cname] = {
                    "tflops": float(v),
                    "kernels_with_flops": int(m.sum()),
                    "of_class_kernels": int((cats == CAT_IDX[cname]).sum()),
                    "vs_dense_bf16_peak": (v / peak) if peak else None,
                }
        out["tflops"] = tf
        return out

    def comm_detail(self, sel, gs, ge, complete):
        cidx = self.a["c_idx"]
        if cidx.size == 0:
            return {}, None, None
        pos = np.full(self.a["g_ts"].size, -1, dtype=np.int64)
        pos[cidx] = np.arange(cidx.size)
        d = np.zeros(cidx.size)
        p = pos[sel]
        m = p >= 0
        d[p[m]] = (ge - gs)[m]
        clipped = np.zeros(cidx.size, dtype=bool)
        clipped[p[m]] = ~complete[m]
        return (
            communication.bandwidth_table(
                self.comm,
                cidx,
                d,
                self.meta["device"]["name"],
                self.opts,
                clipped=clipped,
            ),
            d,
            clipped,
        )
