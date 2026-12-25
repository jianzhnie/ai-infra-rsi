"""Offline GEMM record validation and timer contracts. No accelerator launches."""

import copy
import json
import subprocess
import sys

import pytest
from workflow_samples import gemm_run

from autoresearch.benchmarks.evidence import summarize
from autoresearch.benchmarks.gemm import bf16_row, gemm_tflops, median_latency_us


@pytest.mark.parametrize(
    "samples", [[], [0], [-1], [1, float("nan"), 2], [float("inf")]]
)
def test_invalid_device_timings_are_not_reported(samples) -> None:
    with pytest.raises(ValueError, match="latency_ms"):
        median_latency_us(samples)


def test_bf16_gemm_reports_logical_work_and_single_pass_bytes() -> None:
    row = bf16_row("example", 10, 20, 30, 2)
    assert row == {
        "case": "example",
        "shape": "10x20x30",
        "us": 2,
        "tflops": 0.006,
        "gbps": 1.1,
    }
    assert bf16_row("example", 10, 20, 30, 2, slots=4) == {**row, "slots": 4}
    assert gemm_tflops(10, 20, 30 * 8, 2) == 8 * row["tflops"]


@pytest.mark.parametrize(
    "name,slots", [("", 1), ("gemm", True), ("gemm", 0), ("gemm", 1.0)]
)
def test_gemm_row_rejects_ambiguous_case_or_rotation(name, slots):
    with pytest.raises(ValueError):
        bf16_row(name, 2, 4, 8, 1, slots=slots)


@pytest.mark.parametrize("us", [1e-320, 1e308])
def test_gemm_rates_never_publish_nonfinite_or_underflowed_values(us):
    with pytest.raises(ValueError):
        bf16_row("case", 2, 4, 8, us)


def test_graph_raw_rounds_are_normalized_once():

    raw = gemm_run()
    original = copy.deepcopy(raw)
    report = summarize(raw)
    assert raw == original and report["scope"] == "device_microbenchmark_only"
    (case,) = report["cases"]
    (variant,) = case["variants"]
    assert case["calls_per_round"] == 12
    assert case["logical_flops"] == 2 * 3 * 4 * 8
    assert variant["latency_us"]["median"] == pytest.approx(200)
    assert variant["latency_us"]["p99"] == pytest.approx(298)
    assert variant["logical_gbps"] == pytest.approx(136 / 200000)
    assert variant["checks"] == 2
    assert variant["max_witness_abs_error"] == 0.125


def test_rs_global_work_padding_and_same_round_stragglers():

    (case,) = summarize(gemm_run("gemm_rs"))["cases"]
    standard, symmetric = case["variants"]
    assert case["padded_m"] == 4 and case["k_global"] == 16
    assert case["logical_flops"] == 2 * 3 * 4 * 16
    assert standard["latency_us"]["median"] == 3000
    assert standard["tflops"] == pytest.approx(384 / 3e9)
    assert "logical_gbps" not in standard
    assert [r["slowest_ranks"] for r in standard["rounds"]] == [[0], [1], [0, 1]]
    assert standard["rounds"][1]["rank_spread_us"] == 3000
    assert symmetric["checks"] == 4
    assert case["symmetric_speedup"] == pytest.approx(1.5)


@pytest.mark.parametrize(
    "fault",
    [
        "extra",
        "count",
        "elapsed",
        "number",
        "missing",
        "rank",
        "slot",
        "output",
        "padding",
        "index",
        "duplicate",
        "variant",
        "layout",
        "zero",
        "bool",
        "inner",
        "method",
    ],
)
def test_gemm_rejects_inconsistent_raw_records(fault):

    raw = gemm_run("gemm_rs")
    case = raw["cases"][0]
    ranks = case["variants"][0]["ranks"]
    witness = ranks[1]["checks"][1]
    if fault == "extra":
        case["tflops"] = 100
    elif fault == "count":
        case["timer"]["rounds"] = 2
    elif fault == "elapsed":
        ranks[1]["elapsed_ms"].pop()
    elif fault == "number":
        witness["actual"] = float("nan")
    elif fault == "missing":
        ranks.pop()
    elif fault == "rank":
        ranks[1]["rank"] = True
    elif fault == "slot":
        witness["slot"] = 0
    elif fault == "output":
        witness["actual"] = 1000
    elif fault == "padding":
        witness.update(index=7, actual=1, reference=0)
    elif fault == "index":
        witness["index"] = 8
    elif fault == "duplicate":
        raw["cases"] *= 2
    elif fault == "variant":
        case["variants"][1]["name"] = "standard"
    elif fault == "layout":
        case["layout"] = "NN"
    elif fault == "zero":
        ranks[1]["elapsed_ms"][0] = 0
    elif fault == "bool":
        ranks[1]["elapsed_ms"][0] = True
    elif fault == "inner":
        case["timer"]["inner"] = 3
    else:
        case["timer"]["method"] = "cupti"
    with pytest.raises(ValueError):
        summarize(raw)


@pytest.mark.parametrize(
    "entry", ["cupti_microbenchmark", "graph_replay_benchmark", "multi_gpu_gemm_rs"]
)
def test_device_benchmark_cli_help_is_offline(entry):
    result = subprocess.run(
        [sys.executable, "-S", "-m", f"autoresearch.benchmarks.{entry}", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--output" in result.stdout


def test_raw_output_validates_before_writing_and_never_replaces_a_run(tmp_path):

    from autoresearch.benchmarks.recording import save_record

    target = tmp_path / "raw.json"
    raw = gemm_run("cupti")
    invalid = copy.deepcopy(raw)
    invalid["cases"][0]["variants"][0]["ranks"][0]["checks"][0]["actual"] = False
    with pytest.raises(ValueError):
        save_record(target, invalid)
    assert not target.exists()
    save_record(target, raw)
    assert json.loads(target.read_text()) == raw
    with pytest.raises(FileExistsError):
        save_record(target, gemm_run())
    assert json.loads(target.read_text()) == raw


def test_graph_timer_preserves_raw_intervals_and_legacy_per_call(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from autoresearch.benchmarks.graph_replay_benchmark import (
        graph_elapsed_ms,
        graph_samples_ms,
    )

    replayed = []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            self.start = len(replayed)

        def elapsed_time(self, end):
            return 4 * (end.start - self.start)

    graph = SimpleNamespace(replay=lambda: replayed.append(True))
    cuda = SimpleNamespace(
        CUDAGraph=lambda: graph,
        graph=lambda g: nullcontext(),
        Event=Event,
        synchronize=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    calls = [lambda: None, lambda: None]
    assert graph_elapsed_ms(calls, 2, 3, 2) == [12, 12]
    assert graph_samples_ms(calls, 2, 3, 2) == [1, 1]
    with pytest.raises(ValueError):
        graph_samples_ms(calls, True, 3, 2)


@pytest.mark.parametrize(
    "options",
    [["--m", "0"], ["--samples", "0"], ["--warmup-replays", "-1"], ["--k", "8", "8"]],
)
def test_invalid_multi_gpu_inputs_rejected_before_import(options):
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "autoresearch.benchmarks.multi_gpu_gemm_rs",
            *options,
        ],
        text=True,
        capture_output=True,
    )
    assert (
        result.returncode == 2
        and "error:" in result.stderr
        and "Traceback" not in result.stderr
    )


def test_multi_gpu_timer_rotates_without_reducing_local_intervals(monkeypatch):
    from types import SimpleNamespace

    from autoresearch.benchmarks.multi_gpu_gemm_rs import benchmark_graphs

    timeline = []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            self.position = len(timeline)

        def synchronize(self):
            pass

        def elapsed_time(self, end):
            assert end.position == self.position + 1
            return timeline[self.position]

    cuda = SimpleNamespace(Event=Event, synchronize=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))

    def graph(number):
        return SimpleNamespace(replay=lambda: timeline.append(number))

    graphs = {"standard": [graph(1), graph(2)], "symmetric": [graph(3), graph(4)]}
    result = benchmark_graphs(graphs, 1, 3, lambda: timeline.append(0))
    assert timeline == [0, 1, 0, 3, 0, 1, 0, 3, 0, 4, 0, 2, 0, 1, 0, 3]
    assert result == {"standard": [1, 2, 1], "symmetric": [3, 4, 3]}


@pytest.mark.parametrize(
    "entry", ["cupti_microbenchmark", "graph_replay_benchmark", "multi_gpu_gemm_rs"]
)
def test_raw_destination_conflict_stops_before_device_init(tmp_path, entry):
    target = tmp_path / "existing.json"
    target.write_text("prior run")
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            f"autoresearch.benchmarks.{entry}",
            "--output",
            target,
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2 and "already exists" in result.stderr
    assert target.read_text() == "prior run"


def test_rs_same_workspace_cannot_change_reference_between_allocators():

    raw = gemm_run("gemm_rs")
    raw["cases"][0]["variants"][1]["ranks"][0]["checks"][0]["reference"] = 2.25
    with pytest.raises(ValueError, match="reference"):
        summarize(raw)


def test_gemm_pair_rejects_relabelled_raw_intervals():

    from autoresearch.performance.kernels import compare_gemm

    base = gemm_run()
    candidate = copy.deepcopy(base)
    rank = candidate["cases"][0]["variants"][0]["ranks"][0]
    rank["checks"][0].update(index=1, reference=3.125, actual=3.0)
    with pytest.raises(ValueError, match="timing"):
        compare_gemm(base, candidate)
