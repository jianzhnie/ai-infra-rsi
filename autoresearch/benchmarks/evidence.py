"""Replay BF16 GEMM timing intervals and numerical witnesses without device libraries."""

from autoresearch.common.json_io import json_fingerprint
from autoresearch.common.stats import sorted_percentile, summarize_samples
from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    finite_value,
    nonnegative_integer,
    required_text,
    unique_records,
)
from autoresearch.performance.findings import aligned_rank_times

from .gemm import bf16_row, gemm_tflops

FORMAT = "bf16-gemm-v1"
CASE_FIELDS = {"case_id", "m", "n", "k_per_rank", "seed", "layout", "timer", "variants"}
# (absolute, relative) for the existing single-device and reduce-scatter templates.
TOLERANCES = {"graph": (0.1, 0.1), "cupti": (0.1, 0.1), "gemm_rs": (4.0, 0.05)}


def validate_timer(timer, world):
    exact_fields(
        timer, {"method", "slots", "inner", "replays", "warmup", "rounds"}, "timer"
    )
    method = required_text(timer["method"], "method")
    if method not in TOLERANCES or (method == "gemm_rs") != (world > 1):
        raise ValueError("Timing method does not match the device count")
    for key in ("slots", "inner", "replays", "warmup", "rounds"):
        nonnegative_integer(timer[key], key, positive=key != "warmup")
    if method != "graph":
        if (
            timer["inner"] != 1
            or timer["replays"] != 1
            or (method == "cupti" and timer["slots"] != 1)
        ):
            raise ValueError("Only rotating graph timing batches calls within a round")
        return 1
    return timer["slots"] * timer["inner"] * timer["replays"]


def validate_witness(row, slot, rank, rows, m, n, atol, rtol):
    exact_fields(row, {"slot", "index", "reference", "actual"}, "numerical witness")
    index = nonnegative_integer(row["index"], "index")
    if nonnegative_integer(row["slot"], "slot") != slot or index >= rows * n:
        raise ValueError("Unexpected numerical witness location")
    reference = finite_value(row["reference"], "reference")
    actual = finite_value(row["actual"], "actual")
    error = abs(actual - reference)
    if rank * rows + index // n >= m and (reference != 0 or actual != 0):
        raise ValueError("Nonzero padded reduce-scatter row")
    if error > atol + rtol * abs(reference):
        raise ValueError(f"Numerical mismatch on rank {rank}, slot {slot}")
    return error


def validate_slots(checks, timer, rank, rows, m, n):
    if not isinstance(checks, list) or len(checks) != timer["slots"]:
        raise ValueError("Expected numerical evidence for each workspace")
    atol, rtol = TOLERANCES[timer["method"]]
    maximum = 0.0
    for slot, row in enumerate(checks):
        error = validate_witness(row, slot, rank, rows, m, n, atol, rtol)
        maximum = max(maximum, error)
    return maximum


def _variant(variant, case, world, rows, calls):
    timer = case["timer"]
    ranks = variant["ranks"]
    if not isinstance(ranks, list) or len(ranks) != world:
        raise ValueError("Expected every global rank")
    maximum = 0.0
    for rank, row in enumerate(ranks):
        exact_fields(row, {"rank", "elapsed_ms", "checks"}, "rank record")
        if nonnegative_integer(row["rank"], "rank") != rank:
            raise ValueError("Expected ordered global ranks")
        samples = row["elapsed_ms"]
        if not isinstance(samples, list) or len(samples) != timer["rounds"]:
            raise ValueError("Incomplete rank timing samples")
        maximum = max(
            maximum,
            validate_slots(row["checks"], timer, rank, rows, case["m"], case["n"]),
        )
    rounds = []
    for index in range(timer["rounds"]):
        # Divide the full elapsed event interval just once. Global synchronization
        # only establishes a common round, never a shared timestamp origin.
        times = {
            rank: finite_number(row["elapsed_ms"][index], "elapsed_ms") / calls * 1000
            for rank, row in enumerate(ranks)
        }
        rounds.append({"round": index, **aligned_rank_times(times, world)})
    ordered = sorted(r["wall_us"] for r in rounds)
    summary = summarize_samples(ordered, "latency_us", allow_zero=False, minimum=1)
    summary.update(
        p90=sorted_percentile(ordered, 0.90), p99=sorted_percentile(ordered, 0.99)
    )
    us = summary["median"]
    summary["relative_spread"] = finite_number(
        (ordered[-1] - ordered[0]) / us, "relative spread", allow_zero=True
    )
    m, n, k = case["m"], case["n"], case["k_per_rank"] * world
    result = {
        "name": variant["name"],
        "rounds": rounds,
        "timed_slots": min(timer["slots"], timer["rounds"])
        if world > 1
        else timer["slots"],
        "latency_us": summary,
        "checks": world * timer["slots"],
        "max_witness_abs_error": maximum,
        "tflops": gemm_tflops(m, n, k, us),
    }
    if world == 1:
        result["logical_gbps"] = bf16_row(case["case_id"], m, n, k, us)["gbps"]
    return result


def _check_shared_reference(standard, symmetric):
    # Both variants consume the very same AllReduce reference for each slot.
    for a, b in zip(standard["ranks"], symmetric["ranks"], strict=True):
        for x, y in zip(a["checks"], b["checks"], strict=True):
            if x["index"] == y["index"] and x["reference"] != y["reference"]:
                raise ValueError("Conflicting reduce-scatter reference values")


def _case(case, world):
    for key in ("m", "n", "k_per_rank"):
        nonnegative_integer(case[key], key, positive=True)
    nonnegative_integer(case["seed"], "seed")
    calls = validate_timer(case["timer"], world)
    names = ["standard", "symmetric"] if world > 1 else ["torch_mm"]
    variants = list(
        unique_records(case["variants"], {"name", "ranks"}, "variant", "name")
    )
    if [v["name"] for v in variants] != names or case["layout"] != (
        "NT" if world > 1 else "NN"
    ):
        raise ValueError("Unexpected GEMM layout or variant")
    m, n, k = case["m"], case["n"], case["k_per_rank"] * world
    rows = (m + world - 1) // world
    results = [_variant(v, case, world, rows, calls) for v in variants]
    result = {
        **case,
        "variants": results,
        "calls_per_round": calls,
        "workspace_policy": (
            "fixed"
            if case["timer"]["slots"] == 1
            else "rotate_weights"
            if world == 1
            else "rotate_inputs_and_weights"
        ),
        "k_global": k,
        "padded_m": rows * world,
        "logical_flops": 2 * m * n * k,
    }
    if world > 1:
        _check_shared_reference(*variants)
        result["symmetric_speedup"] = finite_number(
            results[0]["latency_us"]["median"] / results[1]["latency_us"]["median"],
            "speedup",
        )
    return result


def summarize(raw):
    exact_fields(raw, {"format", "environment", "cases"}, "GEMM record")
    if raw["format"] != FORMAT:
        raise ValueError("Unknown GEMM record format")
    env = exact_fields(
        raw["environment"],
        {"device", "device_count", "framework", "runtime"},
        "GEMM environment",
    )
    for field in ("device", "framework", "runtime"):
        required_text(env[field], field)
    world = nonnegative_integer(env["device_count"], "device_count", positive=True)
    cases = [
        _case(c, world)
        for c in unique_records(raw["cases"], CASE_FIELDS, "GEMM case", "case_id")
    ]
    return {
        "scope": "device_microbenchmark_only",
        "environment": env,
        "raw_sha256": json_fingerprint(raw),
        "cases": cases,
    }
