"""Fresh copies of the published workflow examples for each offline test."""

from pathlib import Path

from autoresearch.common.json_io import read_json


def replay_spec():
    return read_json(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/run-bounded-optimization-loop/templates/replay.json"
    )


def kernel_replay():
    spec = replay_spec()
    ev = spec["trials"][1]["evidence"]
    record = ev["benchmark"]
    record["objective"].update(metric="latency", direction="minimize")
    ev["checks"].update(
        numerics="passed", dispatch="passed", representative_shapes="passed"
    )
    for arm, samples in zip(
        record["arms"], [[99, 100, 101], [89, 90, 91]], strict=True
    ):
        arm["raw_metrics"].update(unit="ms", samples=samples)
    return spec


def kernel_case_replay():
    return read_json(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/optimize-kernel-end-to-end/templates/caller-replay.json"
    )


def training_windows():
    return read_json(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/compare-performance-runs/templates/benchmark-windows.json"
    )
