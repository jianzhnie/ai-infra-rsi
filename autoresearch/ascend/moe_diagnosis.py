"""Local phase maxima and same-step peer checks for torch_npu MoE traces."""

from autoresearch.common.stats import linear_percentile
from autoresearch.performance.findings import aligned_rank_times, validate_findings

from .moe_evidence import route_plans


def _phase_peak(steps, field):
    # A partial world can understate both the maximum and the tail percentile.
    maxima = []
    for step in steps:
        values = [r[field] for r in step["ranks"]]
        if None not in values:
            maxima.append(max(values))
    result = {
        "complete_steps": len(maxima),
        "p99_us": None,
        "max_us": None,
        "peak_step": None,
        "peak_ranks": [],
    }
    if len(maxima) == len(steps):
        peak = max(maxima)
        index = maxima.index(peak)
        result.update(
            p99_us=linear_percentile(maxima, 0.99),
            max_us=peak,
            peak_step=index,
            peak_ranks=[r["rank"] for r in steps[index]["ranks"] if r[field] == peak],
        )
    return result


def _probe(phase, rows, rank):
    row = rows[rank]
    if phase == "host_after_add":
        if row["runtime_after_add_us"] is None:
            return "Runtime coverage is unknown. Check synchronization API visibility before attributing the host gap."
        parts = (
            "before_sync_us",
            "runtime_after_add_us",
            "sync_outside_runtime_us",
            "after_sync_us",
        )
        largest = max(parts, key=row.get)
        return f"Check {largest} ({row[largest]:g} us) against host scheduling and runtime calls. Device Add has completed."
    if phase == "dispatch":
        precursor = "pre_dispatch_us"
        check = "Check barrier return and host submission before blaming the link."
    else:
        precursor = "between_us"
        check = "Compare peer matmul and host AllToAll calls before attributing return wait."
    peer = max(
        (other for other in rows if other["rank"] != rank), key=lambda r: r[precursor]
    )
    field = phase + "_us"
    return (
        f"Same-step peer rank {peer['rank']} has local {precursor}={peer[precursor]:g} "
        f"and {field}={peer[field]:g}. {check} Local durations do not establish arrival order."
    )


def summarize_profile(plan, ranks):
    """Compare like phases, retaining all ranks without subtracting remote clocks."""
    routes = route_plans(plan)
    steps = []
    world = len(plan["send"])
    traffic = [
        [
            (sum(layout["send"][rank]), sum(layout["recv"][rank]))
            for rank in range(world)
        ]
        for layout in routes
    ]
    for index, local in enumerate(zip(*(r["steps"] for r in ranks), strict=True)):
        # Both ordinary warmup and one profiler warmup consume a route.
        route = (plan["moe"]["warmup"] + 1 + index) % len(routes)
        rows = [
            {
                **row,
                "rank": rank,
                "artifact_id": ranks[rank]["source"],
                "send_rows": traffic[route][rank][0],
                "recv_rows": traffic[route][rank][1],
            }
            for rank, row in enumerate(local)
        ]
        times = aligned_rank_times(
            {r["rank"]: r["span_us"] for r in rows}, len(plan["send"])
        )
        steps.append({"step": index, "route_index": route, **times, "ranks": rows})
    phases = {
        key: _phase_peak(steps, key)
        for key in steps[0]["ranks"][0]
        if key.endswith("_us")
    }
    findings = []
    for phase in ("dispatch", "return", "host_after_add"):
        peak = phases[phase + "_us"]
        if not peak["max_us"]:
            continue
        index = peak["peak_step"]
        rows = steps[index]["ranks"]
        for rank in peak["peak_ranks"]:
            row = rows[rank]
            findings.append(
                {
                    "phase": phase,
                    "rank": rank,
                    "shape": f"FP32 top2 send={row['send_rows']} recv={row['recv_rows']} hidden={plan['hidden']}",
                    "duration_us": peak["max_us"],
                    "critical_path": False,
                    "source_artifact": row["artifact_id"],
                    "confidence": "low",
                    "hypothesis": f"moe_step_{index}: " + _probe(phase, rows, rank),
                    "next_skill": "ascend-profiler-analysis"
                    if phase == "host_after_add"
                    else "profile-collective-communication",
                }
            )
    return {
        "scope": "profiled_steps_only",
        "steps": steps,
        "phases": phases,
        "findings": validate_findings({"version": 1, "findings": findings}),
    }
