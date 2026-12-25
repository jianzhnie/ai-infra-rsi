# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU activity unions, exclusive ownership and overlap in one clipped step."""

import numpy as np

from autoresearch.common.stats import pct

from . import intervals, step_phases, taxonomy

CATS = taxonomy.KERNEL_CATEGORIES
CAT_IDX = {c: i for i, c in enumerate(CATS)}
N_COMPUTE = len(taxonomy.COMPUTE_CLASSES)
N_COMM = len(taxonomy.COMM_DIMS)
COMPUTE_IDS = list(range(N_COMPUTE))
COMM_IDS = list(range(N_COMPUTE, N_COMPUTE + N_COMM))
MEMCPY_IDS = list(range(N_COMPUTE + N_COMM, len(CATS)))


class WindowActivity:
    """Keep concurrent activity separate from the single owner of each wall interval."""

    def __init__(self, starts, ends, categories, phases, t0, t1):
        self.categories = categories
        unions = []
        for category in range(len(CATS)):
            mask = categories == category
            unions.append(
                intervals.union(starts[mask], ends[mask])
                if mask.any()
                else intervals.EMPTY
            )
        self.lo, self.hi, self.phase = step_phases.partition(
            [edge for pair in unions for edge in pair],
            phases,
            step_phases.PRIORITY,
            t0,
            t1,
        )
        self.lengths = self.hi - self.lo
        self.active = np.zeros((len(CATS), self.lo.size), dtype=bool)
        for c, union in enumerate(unions):
            if union[0].size:
                self.active[c] = intervals.segment_active(union, self.lo, self.hi)
        self.busy = self.active.any(axis=0)
        # Category order defines priority: compute, then communication, then copies.
        self.owner = np.argmax(self.active, axis=0)
        self.exclusive = self._exclusive(self.busy)
        self.compute_us = float(self.exclusive[COMPUTE_IDS].sum())
        self.comm_us = float(self.exclusive[COMM_IDS].sum())
        self.memcpy_us = float(self.exclusive[MEMCPY_IDS].sum())
        self.union_us = [intervals.total(u) for u in unions]
        self.sums = np.bincount(categories, weights=ends - starts, minlength=len(CATS))
        self.counts = np.bincount(categories, minlength=len(CATS))

    def _exclusive(self, mask):
        return np.bincount(
            self.owner[mask], weights=self.lengths[mask], minlength=len(CATS)
        )

    def breakdown(self, byte_counts, indices, complete):
        compute_active = self.active[:N_COMPUTE].any(axis=0)
        comm_active = self.active[N_COMPUTE : N_COMPUTE + N_COMM].any(axis=0)
        compute, comm, memcpy = {}, {}, {}
        for c, name in enumerate(CATS):
            row = {
                "exclusive_us": float(self.exclusive[c]),
                "union_us": self.union_us[c],
            }
            if c < N_COMPUTE:
                compute[name] = row
            elif c < N_COMPUTE + N_COMM:
                exposed = float(self.lengths[self.active[c] & ~compute_active].sum())
                row["exposed_us"] = exposed
                row["overlapped_us"] = self.union_us[c] - exposed
                comm[name] = row
            else:
                row["exposed_us"] = float(
                    self.lengths[self.active[c] & ~compute_active & ~comm_active].sum()
                )
                row["overlap_compute_us"] = float(
                    self.lengths[self.active[c] & compute_active].sum()
                )
                memcpy[name] = row
            row["sum_us"] = float(self.sums[c])
            row["count"] = int(self.counts[c])
            if c in MEMCPY_IDS:
                mask = self.categories == c
                row["clipped_count"] = int((mask & ~complete).sum())
                row["bytes"] = float(byte_counts[indices[mask & complete]].sum())
        return compute, comm, memcpy

    def phase_breakdown(self, fine, host_by_phase):
        phases = {}
        for pi, p in enumerate(taxonomy.PHASES):
            m = self.phase == pi
            pw = float(self.lengths[m].sum())
            if pw <= 0:
                continue
            ex = self._exclusive(m & self.busy)
            pset = intervals.runs(m, self.lo, self.hi)
            pf = intervals.overlap_total(fine, pset)
            ph = host_by_phase.get(p, {})
            phases[p] = {
                "wall_us": pw,
                "compute": float(ex[COMPUTE_IDS].sum()),
                "comm_exposed": float(ex[COMM_IDS].sum()),
                "comm_exposed_by_dim": {
                    CATS[c]: float(ex[c]) for c in COMM_IDS if ex[c] > 0
                },
                "memcpy_exposed": float(ex[MEMCPY_IDS].sum()),
                "host": {c: v for c, v in ph.items() if c != "_unattributed"},
                "unattributed_idle": ph.get("_unattributed", 0.0),
                "fine_idle": pf,
            }
        return phases

    def kernel_share(self, wall):
        """Report summed activity and conserved wall time side by side."""
        sums, excl = self.sums, self.exclusive
        ksum = float(sums.sum())
        share = {"compute": (float(sums[COMPUTE_IDS].sum()), self.compute_us)}
        for c in COMM_IDS:
            if self.counts[c]:
                share[CATS[c]] = (float(sums[c]), float(excl[c]))
        share["memcpy"] = (float(sums[MEMCPY_IDS].sum()), self.memcpy_us)
        return {
            "gpu_activity_sum_us": ksum,
            "rows": {
                k: {
                    "sum_us": s,
                    "pct_of_gpu_activity_sum": pct(s, ksum),
                    "step_us": e,
                    "pct_of_step": pct(e, wall),
                }
                for k, (s, e) in share.items()
            },
            "note": "pct_of_gpu_activity_sum = summed kernel/memcpy durations (overlap counted twice); "
            "pct_of_step = exposed share of step wall (the conserved buckets)",
        }
