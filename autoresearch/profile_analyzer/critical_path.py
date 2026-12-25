"""Observed GPU dependency chains within one rank and one ProfilerStep."""

from collections import defaultdict

import numpy as np

from autoresearch.common.validation import finite_value

from . import intervals
from .gpu_activity import N_COMM, N_COMPUTE
from .parse import GPU_KINDS


class Dependencies:
    """Index raw ordinals separately so normal rank caches need no extra columns."""

    def __init__(self):
        self.slices = []
        self.flows = defaultdict(list)

    def track(self, events):
        for index, event in enumerate(events):
            yield event  # the rank parser validates this event before we resume
            phase, cat = event.get("ph"), event.get("cat")
            if phase == "X" and cat in GPU_KINDS:
                args = event.get("args") or {}
                self.slices.append(
                    (
                        index,
                        event.get("pid"),
                        event.get("tid"),
                        args.get("stream"),
                        args.get("device"),
                    )
                )
            elif phase in ("s", "t", "f") and cat not in ("ac2g", "fwdbwd"):
                key = (cat, event.get("scope"), event.get("id"))
                ts = finite_value(event.get("ts"), f"flow event {index} ts")
                self.flows[key].append(
                    (phase, (event.get("pid"), event.get("tid"), ts), index)
                )

    def _links(self, nodes, starts, ends, t0, t1):
        """Only a unique GPU finish -> start pair can join different streams."""
        edges = defaultdict(list)
        if not self.flows:
            return edges, 0
        # Index only requested endpoints. Flows are typically sparse compared
        # with the many thousands of GPU slices in a step.
        sources = {}
        targets = {}
        for points in self.flows.values():
            for phase, key, _ in points:
                if t0 <= key[2] <= t1:
                    (sources if phase == "s" else targets)[key] = []
        for i, (_, pid, tid, _, _) in enumerate(nodes):
            if tid is not None:
                if (pid, tid, ends[i]) in sources:
                    sources[pid, tid, ends[i]].append(i)
                if (pid, tid, starts[i]) in targets:
                    targets[pid, tid, starts[i]].append(i)
        unresolved = 0
        for (_, _, identifier), points in self.flows.items():
            if not any(t0 <= point[1][2] <= t1 for point in points):
                continue
            if len(points) == 2 and type(identifier) in (int, str):
                origin, finish = sorted(points, key=lambda point: point[0] != "s")
                src = sources.get(origin[1], [])
                dst = targets.get(finish[1], [])
                if (
                    origin[0] == "s"
                    and finish[0] == "f"
                    and len(src) == len(dst) == 1
                    and ends[src[0]] <= starts[dst[0]]
                ):
                    edges[dst[0]].append((src[0], [origin[2], finish[2]]))
                    continue
            unresolved += 1
        return edges, unresolved

    def longest_chain(self, selection, starts, ends, categories, activity, t0, t1):
        if not len(selection):
            return {"status": "unknown", "reason": "no_gpu_activity"}
        nodes = [self.slices[i] for i in selection]
        if any(
            pid is None or stream is None or device is None
            for _, pid, _, stream, device in nodes
        ):
            return {"status": "unknown", "reason": "missing_stream_identity"}
        links, unresolved = self._links(nodes, starts, ends, t0, t1)
        # Positive half-open intervals make the start order topological. Waiting
        # between two dependent events has no proven owner and carries no weight.
        last = {}
        parents = {}
        scores = {}
        for index in np.argsort(starts, kind="stable"):
            _, pid, _, stream, device = nodes[index]
            lane = pid, device, stream
            options = links.get(index, [])
            if lane in last:
                previous = last[lane]
                if ends[previous] > starts[index]:
                    return {"status": "unknown", "reason": "overlapping_stream_events"}
                options.append((previous, None))
            last[lane] = index
            scores[index] = ends[index] - starts[index]
            if options:
                parent, flow = max(
                    options, key=lambda pair: (scores[pair[0]], -pair[0])
                )
                scores[index] += scores[parent]
                parents[index] = (parent, flow)
        best = max(scores, key=scores.get)
        path = [best]
        flows = []
        while path[-1] in parents:
            parent, flow = parents[path[-1]]
            if flow:
                flows.append(flow)
            path.append(parent)
        path.reverse()
        work = float(scores[best])
        return {
            "status": "observed_lower_bound",
            "event_indices": [nodes[i][0] for i in path],
            "flow_edges": list(reversed(flows)),
            "unresolved_flows": unresolved,
            "start_us": float(starts[path[0]]),
            "end_us": float(ends[best]),
            "work_us": work,
            "gap_us": max(0.0, float(ends[best] - starts[path[0]]) - work),
            "exposed_us": _exposure(path, starts, ends, categories, activity),
        }


def _exposure(path, starts, ends, categories, activity):
    """Intersect the chain with the same wall-time owners as the step ledger."""
    result = {}
    for name, low, high in (
        ("compute", 0, N_COMPUTE),
        ("comm_exposed", N_COMPUTE, N_COMPUTE + N_COMM),
        ("memcpy_exposed", N_COMPUTE + N_COMM, len(activity.active)),
    ):
        selected = [i for i in path if low <= categories[i] < high]
        owned = activity.busy & (activity.owner >= low) & (activity.owner < high)
        result[name] = intervals.overlap_total(
            intervals.union(starts[selected], ends[selected]),
            intervals.runs(owned, activity.lo, activity.hi),
        )
    return result
