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


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_kernel_names_cannot_claim_a_callsite(query):
    from autoresearch.profile_analyzer.triage import kernels, overlap

    assert kernels.relaxed_kernel_entry_lookup({"gemm": {"sites": []}}, query) is None
    stats = overlap.KernelSourceStats("gemm")
    assert overlap.relaxed_source_stats_lookup({"gemm": stats}, query) is None
    assert kernels.relaxed_kernel_entry_lookup({"": {"sites": []}}, "gemm") is None


@pytest.mark.parametrize("query", ["gemm", "GEMM_v2", "xxgemmxx", "a" * 80 + "b" * 24])
def test_kernel_and_overlap_reports_agree_on_symbol_matches(query):
    from autoresearch.profile_analyzer.triage import kernels, overlap

    name = "a" * 80 + "c" * 24 if len(query) > 96 else "gemm"
    entry = {"sites": []}
    stats = overlap.KernelSourceStats(name)
    assert kernels.relaxed_kernel_entry_lookup({name: entry}, query) is entry
    assert overlap.relaxed_source_stats_lookup({name: stats}, query) is stats


@pytest.mark.parametrize("alias", ["direct", "hardlink", "symlink"])
def test_bundle_preserves_input_reports(tmp_path, alias):
    report = tmp_path / "analysis_train.txt"
    original = "Kernel: matmul\n"
    report.write_text(original)
    output = tmp_path / "out.md"
    if alias == "hardlink":
        output.hardlink_to(report)
    elif alias == "symlink":
        output.symlink_to(report)
    else:
        output = report
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "autoresearch.profile_analyzer",
            "bundle",
            "--analysis-file",
            str(report),
            "-o",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert report.read_text() == original
    assert result.returncode != 0
    assert "input" in result.stderr


@pytest.mark.parametrize("command", ["", "kernels", "compact", "triage", "bundle"])
def test_profiler_help_is_available_without_site_packages(command):
    args = [sys.executable, "-S", "-m", "autoresearch.profile_analyzer"]
    if command:
        args.append(command)
    result = subprocess.run(
        [*args, "--help"], text=True, capture_output=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_rank_analysis_explains_optional_dependency(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "autoresearch.profile_analyzer",
            "--profile-dir",
            str(tmp_path),
        ],
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert ".[profiler]" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    "payload",
    [
        '{"traceEvents":[],"traceEvents":[]}',
        '{"other":[]}',
        '{"traceEvents":"not events"}',
        '{"traceEvents":[1]}',
        '[{"ph":"X","cat":"kernel","name":"a","ts":1,"dur":2,"args":["x"]}]',
        '{"traceEvents":[{"ph":"X","ts":0,"dur":NaN}]}',
    ],
)
def test_triage_cli_rejects_ambiguous_trace_files(tmp_path, payload, capsys):
    path = tmp_path / "rank0.pt.trace.json"
    path.write_text(payload)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--input", str(path)])
    captured = capsys.readouterr()
    assert exc.value.code != 0 and not captured.out
    assert "JSON" in captured.err and "Traceback" not in captured.err


def test_diagnosis_help_and_unprofiled_benchmark_do_not_require_numpy():
    root = Path(__file__).resolve().parents[1]
    baseline = (
        root
        / ".agents/skills/compare-performance-runs/templates/benchmark-windows.json"
    )
    for module, args in [
        ("profile_analyzer", ["diagnose", "--help"]),
        ("workflow.benchmark", [str(baseline)]),
    ]:
        result = subprocess.run(
            [sys.executable, "-S", "-m", "autoresearch." + module, *args],
            cwd=root,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr


def test_recursive_discovery_keeps_one_capture_and_its_server_arguments(tmp_path):
    import os

    for index, (run, stage) in enumerate(
        [("old", "decode"), ("old", "prefill"), ("new", "prefill")], 1
    ):
        folder = tmp_path / run / stage
        folder.mkdir(parents=True)
        (folder.parent / "server_args.json").write_text(json.dumps({"model": run}))
        path = folder / "tp0.trace.json"
        path.write_text('{"traceEvents":[]}')
        os.utime(path, (index, index))
    # An unrelated array of metrics at the root is not a trace.
    (tmp_path / "summary.json").write_text('[{"step":1,"loss":0.1}]')
    traces, metadata = discovery.discover_trace_targets(tmp_path)
    assert traces == [tmp_path / "new/prefill/tp0.trace.json"]
    assert metadata == {"model": "new"}
    (tmp_path / "summary.json").unlink()
    traces, metadata = discovery.discover_trace_targets(tmp_path)
    assert traces == [tmp_path / "new/prefill/tp0.trace.json"]
    assert metadata == {"model": "new"}
    traces, _ = discovery.discover_trace_targets(tmp_path / "old")
    assert [path.parent.name for path in traces] == ["prefill", "decode"]


@pytest.mark.parametrize(
    "marker", ["cuda_graph_stream_compaction", "cuda_graph_pp_merge"]
)
def test_triage_ignores_display_copies_and_rejects_explicit_input(
    tmp_path, marker, capsys
):
    raw = tmp_path / "run/rank0.pt.trace.json"
    raw.parent.mkdir()
    raw.write_text('{"traceEvents":[]}')
    view = tmp_path / "view.json"
    view.write_text(json.dumps({"traceEvents": [], marker: {}}))
    assert discovery.discover_trace_targets(tmp_path)[0] == [raw]
    with pytest.raises(SystemExit):
        cli.main(["--input", str(view)])
    captured = capsys.readouterr()
    assert "display copy" in captured.err and not captured.out


def test_invalid_deflate_does_not_hide_original_or_leak_a_traceback(tmp_path, capsys):
    damaged = tmp_path / "bad.json.gz"
    damaged.write_bytes(gzip.compress(b"[]")[:10] + b"\x07" * 10)
    assert not discovery.file_looks_like_trace(damaged)
    with pytest.raises(SystemExit):
        cli.main(["--input", str(damaged)])
    captured = capsys.readouterr()
    assert "gzip" in captured.err and not captured.out
    with pytest.raises(ValueError, match="gzip"):
        list(trace_io.iter_trace(damaged, {}))


def test_filename_stage_has_priority_over_directory_hints():
    assert discovery.parse_stage(Path("run_prefill/tp0_decode.trace.json")) == "decode"
    assert discovery.parse_stage(Path("decode.trace.json.gz")) == "decode"
    assert discovery.parse_stage(Path("run_decoder/rank0.trace.json")) == "all"


def test_symbol_mapping_does_not_attribute_prefill_sources_to_decode():
    from autoresearch.profile_analyzer.triage import kernels

    entry = {"best_location": "prefill.py:20"}
    payload = {"kernels": {"gemm": entry}}
    mapping = {"stages": {"prefill": payload}, "global": payload}
    local = {"kernels": {"gemm": {"best_location": "decode.py:5"}}}
    assert (
        kernels.resolve_kernel_entry("decode", "gemm", local, mapping)
        == local["kernels"]["gemm"]
    )
    assert kernels.lookup_kernel_map_entry(mapping, "extend", "gemm") == entry
    assert (
        kernels.lookup_kernel_map_entry({"global": payload}, "decode", "gemm") == entry
    )
    assert cli.pick_stage_value({"prefill": payload}, "decode") is None
    assert cli.pick_stage_value({"prefill": payload}, "extend") == payload
    assert cli.pick_stage_value({"all": payload}, "decode") == payload
