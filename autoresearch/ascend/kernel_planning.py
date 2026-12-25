"""Tile sizing and bounded autotuning of verified implementations."""

import time

from autoresearch.common.stats import relative_spread, summarize_samples
from autoresearch.common.validation import finite_number, required_identifier

from .inputs import count, vector


def grid(elements, tile, cores):
    n = count(elements, True)
    tiles = (n + count(tile) - 1) // tile
    return {
        "tile": tile,
        "tiles": tiles,
        "grid": min(tiles, count(cores)),
        "last": (n - 1) % tile + 1 if n else 0,
    }


def tiling(
    elements, cores, ub_bytes, reserved, bytes_per_element, buffers, alignment_elements
):
    available = count(ub_bytes) - count(reserved, True)
    size = count(bytes_per_element) * count(buffers)
    tile = available // size // count(alignment_elements) * alignment_elements
    return dict(**grid(elements, tile, cores), used=tile * size + reserved)


def benchmark_candidates(
    names,
    *,
    build,
    verify,
    synchronize,
    memory,
    budget,
    max_bytes,
    warmup=3,
    repeat=10,
    max_relative_spread=None,
):
    """Run trusted target callbacks. Never import a runner from a JSON input."""
    if (
        not isinstance(names, list)
        or not names
        or len(names) > count(budget)
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid trial list or budget")
    count(max_bytes)
    count(warmup, True)
    if count(repeat) < 3:
        raise ValueError("need at least three measurements")
    if max_relative_spread is not None:
        finite_number(max_relative_spread, "max_relative_spread", allow_zero=True)
    for name in names:
        required_identifier(name, "name")
    samples = []
    for name in names:
        fn = build(name)
        output = fn()
        synchronize()
        correct = verify(output)
        del output
        if type(correct) is not bool:
            raise ValueError("verification must return bool")
        row = {"name": name, "correct": correct, "ms": []}
        samples.append(row)
        if correct:
            for _ in range(warmup):
                fn()
            synchronize()
            memory.reset()
            for _ in range(repeat):
                start = time.perf_counter_ns()
                output = fn()
                synchronize()
                row["ms"].append((time.perf_counter_ns() - start) / 1e6)
                del output
            row["peak_bytes"] = count(memory.peak(), True)
        del fn
    record = {"candidates": samples, "budget": budget, "max_bytes": max_bytes}
    if max_relative_spread is not None:
        record["max_relative_spread"] = max_relative_spread
    return record


def tune(budget, max_bytes, candidates, max_relative_spread=None):
    count(max_bytes)
    spreads = {}
    if max_relative_spread is not None:
        finite_number(max_relative_spread, "max_relative_spread", allow_zero=True)
    if len(candidates) > count(budget):
        raise ValueError("trial budget exceeded")
    ranking = []
    seen = set()
    for row in candidates:
        name = required_identifier(row["name"], "name")
        if name in seen or type(row["correct"]) is not bool:
            raise ValueError("duplicate trial or invalid correctness")
        seen.add(name)
        if row["correct"] and count(row["peak_bytes"], True) <= max_bytes:
            stats = summarize_samples(vector(row["ms"]), "latency", allow_zero=False)
            if max_relative_spread is not None:
                spreads[name] = relative_spread(stats)
                if spreads[name] > max_relative_spread:
                    continue
            ranking.append((stats["median"], name))
    ranking.sort()
    return {
        "status": "passed" if ranking else "failed",
        "ranking": ranking,
        **({"relative_spread": spreads} if max_relative_spread is not None else {}),
        "rejected": sorted(seen - {n for _, n in ranking}),
    }
