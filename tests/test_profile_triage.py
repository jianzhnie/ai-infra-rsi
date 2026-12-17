"""Offline profiler inputs reject live capture and keep trace failures visible."""

import gzip
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from autoresearch.profile_analyzer import trace_io
from autoresearch.profile_analyzer.triage import cli, discovery, frameworks


def test_trace_discovery_does_not_hide_programming_errors(tmp_path: Path) -> None:
    """Malformed files may be skipped, but implementation errors must remain visible."""
    trace_path = tmp_path / "capture.json"
    trace_path.write_text("invalid JSON")
    assert not discovery.file_looks_like_trace(trace_path)
    assert (
        frameworks.resolve_framework(
            "auto", input_path=trace_path, server_args=None, traces=[trace_path]
        )
        == "sglang"
    )
    with patch.object(
        trace_io, "load_trace_json", side_effect=RuntimeError("parser defect")
    ):
        with pytest.raises(RuntimeError, match="parser defect"):
            discovery.file_looks_like_trace(trace_path)
        with pytest.raises(RuntimeError, match="parser defect"):
            frameworks.resolve_framework(
                "auto", input_path=trace_path, server_args=None, traces=[trace_path]
            )


@pytest.mark.parametrize(
    "options",
    [["--url", "http://localhost"], ["--mapping-url", "http://localhost"], []],
)
def test_cli_rejects_online_or_missing_inputs(options: list[str]) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoresearch.profile_analyzer",
            "triage",
            *options,
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2
    assert "error:" in result.stderr


def test_cli_analyzes_local_trace_without_changing_input(tmp_path: Path) -> None:
    trace_path = tmp_path / "sglang_prefill.trace.json"
    trace_path.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": "matmul",
                        "ts": 100,
                        "dur": 20,
                        "pid": 0,
                        "tid": 0,
                        "args": {"device": 0, "stream": 7},
                    }
                ]
            }
        )
    )
    original = trace_path.read_bytes()
    for options in (
        ["--input", str(trace_path)],
        ["--mapping-input", str(trace_path), "--formal-input", str(trace_path)],
    ):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "autoresearch.profile_analyzer",
                "triage",
                "--framework",
                "sglang",
                *options,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        assert "matmul" in result.stdout
        assert trace_path.read_bytes() == original


def test_local_framework_detection_never_contacts_server(tmp_path: Path) -> None:
    trace_path = tmp_path / "profile.trace.json"
    trace_path.write_text(json.dumps({"traceEvents": []}))
    (tmp_path / "server_args.json").write_text(
        json.dumps({"model_path": "test", "tp_size": 2})
    )
    assert (
        cli.resolve_profile_targets(framework="vllm", input_path=str(trace_path))[2]
        == "vllm"
    )
    assert (
        cli.resolve_profile_targets(framework="auto", input_path=str(trace_path))[2]
        == "sglang"
    )


def test_dual_trace_accepts_gzipped_event_lists(tmp_path: Path) -> None:
    path = tmp_path / "sglang.trace.json.gz"
    event = {
        "ph": "X",
        "cat": "kernel",
        "name": "matmul",
        "ts": 100,
        "dur": 20,
        "pid": 0,
        "tid": 0,
        "args": {"device": 0, "stream": 7},
    }
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump([event], stream)
    output = subprocess.check_output(
        [
            sys.executable,
            "-S",
            "-m",
            "autoresearch.profile_analyzer",
            "triage",
            "--mapping-input",
            str(path),
            "--formal-input",
            str(path),
        ],
        text=True,
        timeout=10,
    )
    assert "matmul" in output


def test_bundle_collects_triage_reports_without_numpy(tmp_path: Path) -> None:
    report = tmp_path / "model" / "analysis_sglang.txt"
    report.parent.mkdir()
    report.write_text("Triage View\nKernel: matmul\n")
    output = tmp_path / "bundle.md"
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "autoresearch.profile_analyzer",
            "bundle",
            "--analysis-root",
            str(tmp_path),
            "--output",
            str(output),
        ],
        check=True,
        timeout=10,
    )
    markdown = output.read_text()
    assert "matmul" in markdown
    assert "SGLang" in markdown


@pytest.mark.parametrize(
    ("category", "launch"),
    [("cuda_runtime", "cudaLaunchKernel"), ("cuda_driver", "cuLaunchKernelEx")],
)
def test_overlap_maps_async_kernel_to_launch_scope(tmp_path, category, launch):
    from autoresearch.profile_analyzer.triage import overlap

    def event(cat, name, ts, dur, args, tid=1):
        return {
            "ph": "X",
            "cat": cat,
            "name": name,
            "pid": 1,
            "tid": tid,
            "ts": ts,
            "dur": dur,
            "args": args,
        }

    scope = "vllm/model.py(42): forward"
    raw = [
        event("python_function", scope, 10, 10, {}),
        event("python_function", "vllm/unrelated.py(5): wrong", 11, 5, {}, tid=2),
        event(category, launch, 12, 1, {"correlation": 7}),
        event("kernel", "matmul", 50, 4, {"stream": 7, "correlation": 7}),
    ]
    events, pid = overlap.extract_kernel_events({"traceEvents": raw}, None)
    bundle = overlap.TraceBundle(
        "mapping", tmp_path / "mapping.json", None, raw, events, pid
    )
    stats = overlap.build_kernel_source_map(bundle)["matmul"]
    assert stats.best_scope == scope
    assert stats.best_launch_op == launch


def test_overlap_preserves_stream_zero():
    from autoresearch.profile_analyzer.triage import overlap

    event = {
        "ph": "X",
        "cat": "kernel",
        "name": "matmul",
        "ts": 1,
        "dur": 2,
        "pid": 3,
        "tid": 4,
        "args": {"stream": 0},
    }
    events, _ = overlap.extract_kernel_events({"traceEvents": [event]}, None)
    assert events[0].stream == "0"


@pytest.mark.parametrize(
    "field,value",
    [("ts", "bad"), ("dur", float("inf")), ("ts", True), ("dur", 10**400)],
)
def test_invalid_kernel_times_are_skipped(field, value):
    from autoresearch.profile_analyzer.triage import overlap

    valid = {
        "ph": "X",
        "cat": "kernel",
        "name": "matmul",
        "ts": "1",
        "dur": "2",
        "pid": 3,
        "tid": 4,
        "args": {"stream": 0},
    }
    invalid = {**valid, field: value, "name": "invalid"}
    events, _ = overlap.extract_kernel_events([valid, invalid], None)
    assert len(events) == 1
    from autoresearch.profile_analyzer.triage import kernels

    assert len(kernels.extract_trace_data({"traceEvents": [valid, invalid]})[0]) == 1


@pytest.mark.parametrize("payload", ['{"model":"a","model":"b"}', '["bad"]'])
def test_invalid_server_metadata_reports_path(tmp_path, payload):
    trace = tmp_path / "profile.trace.json"
    trace.write_text('{"traceEvents":[]}')
    config = tmp_path / "server_args.json"
    config.write_text(payload)
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "autoresearch.profile_analyzer",
            "triage",
            "--input",
            str(trace),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert str(config) in result.stderr
    assert "Traceback" not in result.stderr


def test_discovery_uses_selected_rank_for_framework_and_stage_order(tmp_path):
    for name, hint in (
        ("tp1_decode", "tokenspeed"),
        ("tp0_prefill", "vllm"),
        ("tp0_decode", "vllm"),
    ):
        (tmp_path / f"{name}.trace.json").write_text(json.dumps([{"name": hint}]))
    paths, _, framework = cli.resolve_profile_targets(
        input_path=str(tmp_path), framework="auto"
    )
    assert [path.name for path in paths] == [
        "tp0_prefill.trace.json",
        "tp0_decode.trace.json",
    ]
    assert framework == "vllm"
