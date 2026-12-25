# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Infer host phase windows and apply one precedence rule to busy and idle time."""

import numpy as np

from . import intervals, taxonomy

PRIORITY = ("recompute", "optimizer", "backward", "forward")


def infer(rank, by, sel, t0, t1):
    """Build phase intervals from in-window frame indices grouped by kind."""
    a = rank.a
    hn = a["h_name"]
    if not by["backward"] or by["recompute_frame"]:
        autograd = np.array(
            [
                name.startswith("autograd::engine::evaluate_function")
                for name in rank.hnames
            ],
            dtype=bool,
        )
    method = []
    sets = {}
    for k in ("forward", "backward", "optimizer"):
        ii = np.array(by[k], dtype=np.int64)
        sets[k] = (
            intervals.clip(intervals.union(rank.h_start[ii], rank.h_end[ii]), t0, t1)
            if ii.size
            else intervals.EMPTY
        )
    if by["forward"] or by["backward"]:
        method.append("python frames (schedules.forward_step/backward_step)")
    # backward fallback without stacks: autograd engine evaluate_function frames
    if not by["backward"]:
        ev_sel = sel[autograd[hn[sel]]] if sel.size else sel
        if ev_sel.size:
            # bridge sub-ms gaps between consecutive autograd nodes
            u = intervals.union(
                rank.h_start[ev_sel] - 500.0, rank.h_end[ev_sel] + 500.0
            )
            sets["backward"] = intervals.clip((u[0] + 500.0, u[1] - 500.0), t0, t1)
            method.append("autograd evaluate_function spans (no backward_step frames)")
    # recompute: head of each checkpoint-backward frame, up to its first nested autograd node
    rc = np.array(by["recompute_frame"], dtype=np.int64)
    if rc.size:
        ends = []
        for tid in np.unique(a["h_tid"][rc]):
            ti = rank.thread_frames(int(tid))
            evs = ti[autograd[hn[ti]]]
            es = np.sort(rank.h_start[evs])
            r = rc[a["h_tid"][rc] == tid]
            k = np.searchsorted(es, rank.h_start[r], side="right")
            nxt = np.where(
                k < es.size,
                es[np.minimum(k, max(es.size - 1, 0))] if es.size else np.inf,
                np.inf,
            )
            ends.append((rank.h_start[r], np.minimum(rank.h_end[r], nxt)))
        s = np.concatenate([x[0] for x in ends])
        e = np.concatenate([x[1] for x in ends])
        sets["recompute"] = intervals.clip(intervals.union(s, e), t0, t1)
        method.append(
            "checkpoint-backward head (re-forward before first nested autograd node)"
        )
    else:
        sets["recompute"] = intervals.EMPTY
    if by["optimizer"]:
        method.append("Optimizer.step annotation / optimizer step frames")
    n_micro = None
    if by["forward"]:
        n_micro = len(by["forward"])
    return sets, method, n_micro


def partition(bounds, psets, phase_order, t0, t1):
    """Split the timeline at activity and phase edges, then label each piece once."""
    edges = [*bounds]
    for phase in phase_order:
        edges.extend(psets[phase])
    lo, hi = intervals.elementary(np.concatenate(edges), t0, t1)
    labels = np.full(lo.size, taxonomy.PHASES.index("other"), dtype=np.int8)
    for phase in reversed(phase_order):
        if psets[phase][0].size:
            labels[intervals.segment_active(psets[phase], lo, hi)] = (
                taxonomy.PHASES.index(phase)
            )
    return lo, hi, labels
