"""Plan MoE routing and replay timing, memory and soak evidence without device libraries."""

import math

from autoresearch.common.stats import sorted_percentile
from autoresearch.common.validation import (
    exact_fields,
    nonnegative_integer,
    required_mapping,
)
from autoresearch.performance.findings import aligned_rank_times

from .communication import exchange_plan
from .inputs import input_digest


def validate_workload(plan, options):
    limits = {
        "warmup": (1, 1000),
        "steps": (3, 10000),
        "soak_seconds": (0, 86400),
        "max_growth_bytes": (0, 2**63 - 1),
    }
    if isinstance(options, dict) and "windows" in options:
        limits["windows"] = (1, 6)
    fields = set(limits)
    if isinstance(options, dict) and "execution" in options:
        fields.add("execution")
        if options["execution"] not in ("eager", "graph", "graph_counter"):
            raise ValueError("moe execution must be eager, graph or graph_counter")
    for key, choices in (
        ("routing", ("fixed", "rotate")),
        ("sync", ("device", "stream", "reduce")),
    ):
        if isinstance(options, dict) and key in options:
            fields.add(key)
            if options[key] not in choices:
                raise ValueError(f"invalid moe {key}")
    exact_fields(options, fields, "moe")
    for key, (low, high) in limits.items():
        if not low <= nonnegative_integer(options[key], key) <= high:
            raise ValueError(f"{key} must be in [{low}, {high}]")
    if options.get("routing") == "rotate":
        route_plans({**plan, "moe": options})
    if options.get("windows", 1) > 1 and options["soak_seconds"]:
        raise ValueError("multiple windows require a separate soak")
    if plan["mode"] != "hccl" or plan["hidden"] > 1024:
        raise ValueError("moe requires hccl mode and hidden <= 1024")
    for row in plan["send"]:
        slots = sum(row)
        if not slots or slots % 2 or 2 * max(row) > slots:
            raise ValueError(
                "top-2 requires even positive slots and distinct experts per token"
            )
    if any(not sum(row) for row in plan["recv"]):
        raise ValueError("moe requires at least one slot per expert")


def measured_route(opts, step, *, profiled):
    # Each timing window rebuilds both routes. Profiling consumes one extra warmup.
    if opts.get("routing") != "rotate":
        return 0
    return (opts["warmup"] + int(profiled) + step % opts["steps"]) % 2


def _timing_report(rank_us, tokens):
    if (
        not isinstance(rank_us, list)
        or not rank_us
        or any(
            not isinstance(row, list)
            or len(row) < 3
            or any(type(v) is not int or v <= 0 for v in row)
            for row in rank_us
        )
    ):
        raise ValueError("expected at least three positive samples per rank")
    steps = [max(samples) / 1000 for samples in zip(*rank_us, strict=True)]
    raw = {
        "rank_us": rank_us,
        "step_ms": steps,
        "tokens_per_step": tokens,
        "tokens_per_second": tokens * len(steps) * 1000 / math.fsum(steps),
    }
    summary = _tail_summary(raw, range(len(steps)))
    # Keep the original device output contract. Only offline reports include P99.9.
    raw.update({key: summary[key] for key in ("p50_ms", "p99_ms", "max_ms")})
    summary["tokens_per_second"] = raw["tokens_per_second"]
    return raw, summary


def summarize_times(rank_us, tokens):
    raw, _ = _timing_report(rank_us, tokens)
    return raw


def route_plans(plan):
    if plan["moe"].get("routing") != "rotate":
        return [plan]

    send = plan["send"]
    half = len(send) // 2
    shifted = [row[half:] + row[:half] for row in send]
    if shifted == send:
        raise ValueError("rotate requires distinct routing matrices")
    other = exchange_plan(shifted, plan["hidden"], nodes=plan["nodes"])
    if other["cross_node_rows"] != plan["cross_node_rows"]:
        raise ValueError("rotate requires equal cross-node traffic")
    return [plan, other]


RESOURCE_FIELDS = ("capture_us", "peak_allocated_kib", "peak_reserved_kib")


def resource_maxima(windows):
    return {
        field: [
            max(values) for values in zip(*(w[field] for w in windows), strict=True)
        ]
        for field in RESOURCE_FIELDS
    }


def merge_windows(windows):
    # Percentiles are nonlinear. Rebuild the step maxima from the ordered samples.
    first = windows[0]
    samples = [
        [sample for segment in row for sample in segment]
        for row in zip(*(p["rank_us"] for p in windows), strict=True)
    ]
    return {
        **first,
        **summarize_times(samples, first["tokens_per_step"]),
        **resource_maxima(windows),
        "window_resources": [{key: p[key] for key in RESOURCE_FIELDS} for p in windows],
    }


def validate_resources(perf, execution, size):
    for field in RESOURCE_FIELDS:
        values = perf.get(field)
        if not isinstance(values, list) or len(values) != size:
            raise ValueError(f"incomplete MoE {field}")
        for value in values:
            nonnegative_integer(
                value, field, positive=field != "capture_us" or execution != "eager"
            )
    if execution == "eager" and any(perf["capture_us"]):
        raise ValueError("unexpected eager capture")
    if any(
        a > r
        for a, r in zip(
            perf["peak_allocated_kib"], perf["peak_reserved_kib"], strict=True
        )
    ):
        raise ValueError("inconsistent MoE memory peaks")


def _tail_summary(perf, indices):
    # Keep step indices in the original concatenated timing matrix.
    steps = perf["step_ms"]
    ordered = sorted(steps[i] for i in indices)
    slowest = max(indices, key=steps.__getitem__)
    samples = perf["rank_us"]
    timing = aligned_rank_times(
        {rank: row[slowest] for rank, row in enumerate(samples)}, len(samples)
    )
    return {
        "steps": len(indices),
        "p50_ms": sorted_percentile(ordered, 0.5),
        "p99_ms": sorted_percentile(ordered, 0.99),
        "p999_ms": sorted_percentile(ordered, 0.999),
        "max_ms": ordered[-1],
        "slowest_step": slowest,
        "slowest_ranks": timing["slowest_ranks"],
        "rank_spread_us": timing["rank_spread_us"],
    }


def validate_measurements(plan, result, opts):
    """Recompute summaries from raw workers and check all requested soak windows."""
    validate_workload({**plan, "mode": "hccl"}, opts)
    size = len(plan["send"])
    perf = required_mapping(result.get("performance", {}), "MoE performance")
    count = opts.get("windows", 1)
    samples = perf.get("rank_us", [])
    if (
        input_digest(result.get("moe")) != input_digest(opts)
        or not isinstance(samples, list)
        or len(samples) != size
        or any(
            not isinstance(row, list) or len(row) != count * opts["steps"]
            for row in samples
        )
    ):
        raise ValueError("incomplete MoE timing samples")
    # Legacy eager reports predate the optional execution field.
    if count == 1 and "window_resources" in perf:
        raise ValueError("Unexpected window resources")
    resources = (
        count > 1
        or "execution" in opts
        or "execution" in perf
        or any(k in perf for k in RESOURCE_FIELDS)
    )
    if resources:
        execution = opts.get("execution", "eager")
        if perf.get("execution") != execution:
            raise ValueError("mismatched MoE execution mode")
        validate_resources(perf, execution, size)
    if count > 1:
        windows = perf.get("window_resources")
        if not isinstance(windows, list) or len(windows) != count:
            raise ValueError("incomplete window resources")
        for window in windows:
            exact_fields(window, set(RESOURCE_FIELDS), "window resources")
            validate_resources(window, execution, size)
        if any(perf[key] != value for key, value in resource_maxima(windows).items()):
            raise ValueError("inconsistent window resource maxima")
    expected, performance = _timing_report(samples, sum(map(sum, plan["send"])) // 2)
    expected.update(
        dtype="float32",
        cross_node_bytes_per_step=2 * plan["cross_node_rows"] * plan["hidden"] * 4,
    )
    allowed = set(expected)
    if resources:
        allowed.update(("execution", *RESOURCE_FIELDS))
    if count > 1:
        allowed.add("window_resources")
    exact_fields(perf, allowed, "MoE performance summary")
    if any(
        perf[key] != value
        or type(perf[key]) is bool
        or (type(value) is int and type(perf[key]) is not int)
        for key, value in expected.items()
    ) or any(type(value) is bool for value in perf["step_ms"]):
        raise ValueError("inconsistent MoE performance summary")
    if opts.get("routing") == "rotate":
        routes = [[], []]
        for index in range(performance["steps"]):
            routes[measured_route(opts, index, profiled=False)].append(index)
        performance["slowest_route_index"] = measured_route(
            opts, performance["slowest_step"], profiled=False
        )
        performance["routes"] = [
            {"route_index": r, **_tail_summary(expected, group)}
            for r, group in enumerate(routes)
        ]
    summary = {"performance": performance}
    if not opts["soak_seconds"]:
        if "soak" in result:
            raise ValueError("Unexpected MoE soak")
        return summary
    return {**summary, "soak_ms": _validate_soak(result.get("soak", {}), opts, size)}


def _validate_soak(soak, opts, size):
    required_mapping(soak, "MoE soak")
    ranks = soak.get("ranks", [])
    if (
        not isinstance(ranks, list)
        or len(ranks) != size
        or any(not isinstance(row, dict) for row in ranks)
        or soak.get("reason") != ""
        or type(soak.get("steps")) is not int
        or soak["steps"] <= 0
        or soak["steps"] % 100 != 0
        or type(soak.get("elapsed_ms")) is not int
        or any(type(row.get("elapsed_ms")) is not int for row in ranks)
        or soak["elapsed_ms"] != min(row["elapsed_ms"] for row in ranks)
        or soak["elapsed_ms"] < opts["soak_seconds"] * 1000
        or any(
            type(row.get("rank")) is not int
            or row["rank"] != i
            or any(
                type(row.get(key)) is not int or row[key] <= 0
                for key in ("peak_allocated_kib", "reserved_kib")
            )
            or type(row.get("first_error_step")) is not int
            or type(row.get("max_growth_kib")) is not int
            or row["first_error_step"] != 0
            or not 0 <= row["max_growth_kib"] * 1024 <= opts["max_growth_bytes"]
            for i, row in enumerate(ranks)
        )
    ):
        raise ValueError("incomplete or failed MoE soak")
    return soak["elapsed_ms"]
