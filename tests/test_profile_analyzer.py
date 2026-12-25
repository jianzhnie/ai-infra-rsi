"""Behavior regressions for local profiler analysis and trace caches."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

np = pytest.importorskip("numpy")

from autoresearch.profile_analyzer import (  # noqa: E402 -- numpy is optional outside profiler environments
    comm,
    intervals,
    parse,
    pipeline,
    rank_analysis,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def trace_path(tmp_path):
    path = tmp_path / "rank0.pt.trace.json"
    path.write_text(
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
    return path


def test_same_size_rewrite_invalidates_parse_and_analysis_caches(
    trace_path, tmp_path
) -> None:
    """A trace rewritten within one second must not reuse its old timing results."""
    initial_time_ns = 1_700_000_000_100_000_000
    os.utime(trace_path, ns=(initial_time_ns, initial_time_ns))
    cache_directory = tmp_path / "cache"
    options = {"cache_dir": str(cache_directory)}
    first = rank_analysis.analyze_path((str(trace_path), options))
    assert first["primary"]["window"]["wall_us"] == 20
    assert rank_analysis.analyze_path((str(trace_path), options))["cache"][
        "analysis_from_cache"
    ]

    original_size = trace_path.stat().st_size
    trace_path.write_text(trace_path.read_text().replace('"dur": 20', '"dur": 40'))
    os.utime(trace_path, ns=(initial_time_ns + 1, initial_time_ns + 1))
    assert trace_path.stat().st_size == original_size
    second = rank_analysis.analyze_path((str(trace_path), options))
    assert second["primary"]["window"]["wall_us"] == 40
    assert not second["cache"]["parse_from_cache"]
    assert not second["cache"]["analysis_from_cache"]


def test_unwritable_cache_does_not_prevent_trace_analysis(trace_path, tmp_path) -> None:
    """A cache directory that is a regular file must not hide valid trace results."""
    cache_path = tmp_path / "cache"
    cache_path.write_text("occupied")
    result = rank_analysis.analyze_path(
        (str(trace_path), {"cache_dir": str(cache_path)})
    )
    assert result["primary"]["conservation"]["ok"]
    assert result["primary"]["window"]["wall_us"] == 20
    assert result["cache"]["cache_file"] is None


def test_module_cli_emits_json_without_writing_caches(trace_path, tmp_path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoresearch.profile_analyzer",
            "--profile-dir",
            str(trace_path),
            "--json",
            "--no-cache",
            "--jobs",
            "1",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["ranks"][0]["primary"]["conservation"]["ok"]
    assert list(tmp_path.iterdir()) == [trace_path]


def test_interval_partition_conserves_duration_at_shared_boundaries() -> None:
    occupied = intervals.union([5, 0, 2], [7, 2, 5])
    gaps = intervals.complement(occupied, 0, 10)
    assert intervals.total(occupied) + intervals.total(gaps) == 10
    assert intervals.overlap_total(occupied, gaps) == 0
    assert intervals.contains_points(occupied, [0, 7]).tolist() == [True, False]
    assert intervals.intersect(occupied, intervals.union([8], [9]))[0].size == 0


def test_corrupt_parse_cache_is_rebuilt_from_trace(trace_path, tmp_path) -> None:
    cache_directory = tmp_path / "cache"
    _, _, from_cache = parse.load_rank(str(trace_path), cache_dir=str(cache_directory))
    assert not from_cache
    cache_file = next(cache_directory.glob("*.npz"))
    cache_file.write_bytes(b"not a numpy archive")
    _, arrays, from_cache = parse.load_rank(
        str(trace_path), cache_dir=str(cache_directory)
    )
    assert not from_cache
    assert arrays["g_dur"].tolist() == [20]


def test_non_object_analysis_cache_is_ignored(trace_path, tmp_path) -> None:
    """Valid JSON with the wrong shape must not prevent rebuilding an analysis."""
    cache_directory = tmp_path / "cache"
    options = {"cache_dir": str(cache_directory)}
    first = rank_analysis.analyze_path((str(trace_path), options))
    assert "error" not in first
    cache_file = next(cache_directory.glob("*.analysis.json"))
    cache_file.write_text("[]")
    result = rank_analysis.analyze_path((str(trace_path), options))
    assert result["primary"]["conservation"]["ok"]
    assert not result["cache"]["analysis_from_cache"]


def test_missing_rank_is_not_replaced_with_other_ranks(trace_path) -> None:
    with pytest.raises(SystemExit, match="rank 99 not found"):
        rank_analysis.load_run(
            str(trace_path), {"no_cache": True, "jobs": 1}, only_rank=99
        )


def test_missing_step_is_reported_instead_of_using_last_window(trace_path) -> None:
    result = rank_analysis.analyze_path(
        (str(trace_path), {"no_cache": True, "step": "99"})
    )
    assert "ProfilerStep 99 not found" in result["error"]


def test_mixed_unknown_comm_placement_remains_unknown() -> None:
    records = {
        "dim": np.array(["TP", "TP"], dtype=object),
        "ctype": np.array(["allreduce", "allreduce"], dtype=object),
        "bytes": np.array([1000.0, 1000.0]),
        "gsize": np.array([2, 2]),
        "desc": np.array(["", ""], dtype=object),
        "intra": np.array([1, -1], dtype=np.int8),
        "inferred": np.array(["", ""], dtype=object),
    }
    result = comm.bandwidth_table(
        records, np.array([0, 1]), np.array([10.0, 10.0]), "GPU"
    )["TP"]["allreduce"]
    assert result["placement"] == "unknown"
    assert result["nominal_gbps"] is None
    assert result["nominal_link"] is None


def test_merged_memory_module_analyzes_host_cleanup(trace_path) -> None:
    trace = json.loads(trace_path.read_text())
    trace["traceEvents"].append(
        {
            "ph": "X",
            "cat": "python_function",
            "name": "gc.collect",
            "ts": 100,
            "dur": 20,
            "pid": 0,
            "tid": 1,
        }
    )
    trace_path.write_text(json.dumps(trace))
    result = rank_analysis.analyze_path((str(trace_path), {"no_cache": True}))
    management = result["primary"]["memory_mgmt"]
    assert management["cleanup_frames"] == 1
    assert management["by_kind"]["gc_collect"]["calls"] == 1
    assert management["host_s"] == 20 / 1e6


def test_macos_peak_rss_uses_bytes(trace_path) -> None:
    usage = SimpleNamespace(ru_maxrss=2**30)
    with (
        patch.object(rank_analysis.sys, "platform", "darwin"),
        patch.object(rank_analysis.resource, "getrusage", return_value=usage),
    ):
        run = rank_analysis.load_run(str(trace_path), {"no_cache": True, "jobs": 1})
    assert run["timing"]["peak_worker_rss_gib"] == 1.0


def test_invalid_npz_metadata_rebuilds_cache(trace_path, tmp_path):
    cache = str(tmp_path / "cache")
    parse.load_rank(str(trace_path), cache_dir=cache)
    target = next(Path(cache).glob("*.npz"))
    np.savez(target, meta=np.array("[]"))
    _, _, cached = parse.load_rank(str(trace_path), cache_dir=cache)
    assert not cached


def test_failed_analysis_write_cleans_temporary_file(trace_path, tmp_path):
    cache = tmp_path / "cache"
    with patch.object(os, "replace", side_effect=OSError("write failed")):
        rank_analysis.save_analysis(str(trace_path), {}, {"cache_dir": str(cache)})
    assert not list(cache.iterdir())


@pytest.mark.parametrize("values", [[5, 2], [2, 5, 2], [9, 3, 0, 7], [1, 1, 9, 1, 1]])
def test_peer_ranges_exclude_only_the_current_rank(values):
    for index, bounds in enumerate(pipeline._peer_ranges(values)):
        peers = values[:index] + values[index + 1 :]
        assert bounds == (min(peers), np.median(peers), max(peers))


def test_offline_and_profiler_interval_unions_agree():
    from autoresearch.common.stats import occupied_duration

    windows = [[10, 20], [0, 5], [5, 12], [2, 3], [30, 31], [30, 31]]
    starts, ends = zip(*windows, strict=True)
    assert (
        occupied_duration(windows)
        == intervals.total(intervals.union(starts, ends))
        == 21
    )


@pytest.mark.parametrize(
    "raw",
    [
        '{"traceEvents": true}',
        '{"traceEvents": [{} {}]}',
        '{"traceEvents": [],}',
        '{"traceEvents": []} junk',
        '{"traceEvents": [,]}',
    ],
)
def test_stream_rejects_corrupt_trace_before_caching(trace_path, raw):
    trace_path.write_text(raw)
    with pytest.raises(ValueError):
        parse.load_rank(str(trace_path), stream=True)
    assert not list(trace_path.parent.glob("*.npz"))


@pytest.mark.parametrize("chunk", [1, 7, 19])
def test_stream_gzip_across_chunks(tmp_path, monkeypatch, chunk):
    import gzip

    from autoresearch.profile_analyzer import trace_io

    monkeypatch.setattr(trace_io, "STREAM_CHUNK", chunk)
    path = tmp_path / "rank0.pt.trace.json.gz"
    raw = '{"scale": 123.45e-2, "traceEvents": [{"name":"算子"}, {}], "rank": 11}'
    path.write_bytes(gzip.compress(raw.encode()))
    top = {}
    assert list(parse.iter_trace(path, top)) == [{"name": "算子"}, {}]
    assert top == {"scale": 1.2345, "traceEvents": True, "rank": 11}


def test_top_n_cache_matches_uncached_kernel_ranking(trace_path):
    trace = json.loads(trace_path.read_text())
    kernel = trace["traceEvents"][0]
    trace["traceEvents"] = [
        kernel | {"name": f"kernel_{i}", "ts": i * 100, "dur": i + 1} for i in range(35)
    ]
    trace_path.write_text(json.dumps(trace))
    path = str(trace_path)
    rank_analysis.analyze_path((path, {"top_n": 5}))
    larger = rank_analysis.analyze_path((path, {"top_n": 35}))
    reference = rank_analysis.analyze_path((path, {"top_n": 35, "no_cache": True}))
    assert larger["primary"]["kernels"]["top"] == reference["primary"]["kernels"]["top"]
    assert larger["cache"]["parse_from_cache"]
    assert rank_analysis.analyze_path((path, {"top_n": 35}))["cache"][
        "analysis_from_cache"
    ]


def test_large_gap_request_does_not_change_default_analysis(trace_path, capsys):
    from autoresearch.profile_analyzer import cli

    trace = json.loads(trace_path.read_text())
    kernel = trace["traceEvents"][0]
    trace["traceEvents"] = [kernel | {"ts": i * 2000} for i in range(103)]
    trace_path.write_text(json.dumps(trace))
    path = str(trace_path)
    assert (
        cli.main(
            ["gaps", "0", "--profile-dir", path, "--json", "--top", "101", "--no-cache"]
        )
        == 0
    )
    assert len(json.loads(capsys.readouterr().out)) == 101
    default = rank_analysis.analyze_path((path, {"no_cache": True}))
    assert len(default["primary"]["gaps_top"]) == 100


def test_overlapping_phases_conserve_busy_and_idle_time(trace_path):
    kernel = json.loads(trace_path.read_text())["traceEvents"][0]

    def frame(name, ts, dur):
        return {
            "ph": "X",
            "cat": "cpu_op",
            "name": name,
            "ts": ts,
            "dur": dur,
            "pid": 1,
            "tid": 9,
        }

    events = [
        frame("ProfilerStep#5", 0, 6000) | {"cat": "user_annotation"},
        frame("Optimizer.step#Adam", 1000, 4000),
        frame("CheckpointFunctionBackward", 1500, 2000),
        frame("autograd::engine::evaluate_function: MmBackward", 3000, 2500),
        kernel | {"ts": 2000, "dur": 500},
        kernel | {"ts": 3200, "dur": 500},
    ]
    trace_path.write_text(json.dumps({"traceEvents": events}))
    result = rank_analysis.analyze_path((str(trace_path), {"no_cache": True}))
    primary = result["primary"]
    assert primary["conservation"]["ok"]
    phases = primary["phases"]
    assert {name: phase["wall_us"] for name, phase in phases.items()} == {
        "recompute": 1500,
        "optimizer": 2500,
        "backward": 500,
        "other": 1500,
    }
    for phase in phases.values():
        assert phase["wall_us"] == (
            phase["compute"]
            + sum(phase["host"].values())
            + phase["unattributed_idle"]
            + phase["fine_idle"]
        )
    assert result["v1"]["gpu_active_span_ms"] == 1.7
    assert primary["window"]["wall_us"] == 6000


def test_diff_keeps_all_ranks_without_role_metadata(trace_path, capsys):
    from autoresearch.profile_analyzer import cli

    other = trace_path.with_name("rank1.pt.trace.json")
    other.write_bytes(trace_path.read_bytes())
    folder = str(trace_path.parent)
    assert cli.main(["diff", folder, folder, "--no-cache", "--jobs", "1"]) == 0
    text = capsys.readouterr().out
    assert "matched 2 rank(s) by global rank" in text
    assert "A rank 0 -> B rank 0" in text
    assert "A rank 1 -> B rank 1" in text


def test_failed_rank_file_does_not_hide_valid_trace(trace_path):
    invalid = trace_path.with_name("rank0-broken.pt.trace.json")
    invalid.write_text('{"traceEvents": false}')
    result = rank_analysis.load_run(
        str(trace_path.parent), {"jobs": 1, "no_cache": True}
    )
    assert result["coverage"]["ranks_profiled"] == [0]
    assert result["coverage"]["errors"][0]["path"] == str(invalid)
    assert result["duplicates_skipped"] == []


def test_overview_cli_schema_and_legacy_detail_levels(trace_path, capsys):
    from autoresearch.profile_analyzer import cli

    args = ["overview", "--profile-dir", str(trace_path), "--jobs", "1", "--no-cache"]

    def get(*flags):
        assert cli.main([*args, *flags]) == 0
        return capsys.readouterr().out

    header = ["summary", "schema", "analysis_version", "profile_dir", "detail"]
    quick = json.loads(get("--json", "--quick"))
    assert list(quick) == header
    assert quick["schema"] == "profile_analyzer/v2.2"
    compact = json.loads(get("--json"))
    full = json.loads(get("--json-full"))
    assert list(compact) == list(full)
    assert list(full)[:5] == header
    assert "_key" not in full["ranks"][0]
    assert "v1" not in compact["ranks"][0]
    assert (
        full["ranks"][0]["v1"]["total_kernel_ms"] == compact["total_kernel_ms"] == 0.02
    )
    assert (
        full["ranks"][0]["primary"]["buckets_us"]
        == compact["ranks"][0]["primary"]["buckets_us"]
    )
    assert "======== detail ========" not in get("--quick")
    assert "======== detail ========" in get()


def test_phase_cli_reports_invalid_trace_instead_of_missing_primary(trace_path):
    from autoresearch.profile_analyzer import cli

    trace_path.write_text('{"traceEvents": false}')
    with pytest.raises(SystemExit, match="traceEvents"):
        cli.main(["phases", "0", "--profile-dir", str(trace_path), "--no-cache"])


def test_gpu_ownership_and_raw_activity_are_distinct_in_reports(trace_path):
    kernel = json.loads(trace_path.read_text())["traceEvents"][0]
    trace_path.write_text(
        json.dumps(
            {
                "traceEvents": [
                    kernel | {"ts": 0, "dur": 10},
                    kernel | {"name": "ncclDevKernel_AllReduce", "ts": 5, "dur": 15},
                    kernel
                    | {
                        "name": "Memcpy HtoD",
                        "cat": "gpu_memcpy",
                        "ts": 7,
                        "dur": 18,
                        "args": {"device": 0, "stream": 8, "bytes": 4096},
                    },
                ]
            }
        )
    )
    run = rank_analysis.load_run(str(trace_path), {"no_cache": True})
    full = rank_analysis.run_json(run, full=True)
    rank = full["ranks"][0]["primary"]
    assert rank["window"]["wall_us"] == 25
    assert rank["kernel_share"]["gpu_activity_sum_us"] == 43
    assert rank["buckets_us"]["compute"] == 10
    assert rank["buckets_us"]["comm_exposed"] == 10
    assert rank["buckets_us"]["memcpy_exposed"] == 5
    assert sum(row["bytes"] for row in rank["memcpy"].values()) == 4096
    assert full["comm_by_dim"][0]["exposed_us"] == 10
    assert rank["conservation"]["ok"]


@pytest.mark.parametrize(
    "raw",
    [
        '{"traceEvents":[],"traceEvents":[]}',
        '{"rank":1,"rank":2,"traceEvents":[]}',
        '{"traceEvents":[{"args":{"stream":1,"stream":2}}]}',
        '{"traceEvents":[{"ts":NaN}]}',
        '{"traceEvents":[{"dur":1e400}]}',
    ],
)
def test_all_trace_readers_reject_ambiguous_json(trace_path, raw):
    from autoresearch.profile_analyzer.trace_io import load_trace_json

    trace_path.write_text(raw)
    with pytest.raises(ValueError):
        load_trace_json(trace_path)
    for stream in (True, False):
        with pytest.raises(ValueError):
            parse.load_rank(str(trace_path), stream=stream)
    assert not list(trace_path.parent.glob("*.npz"))


@pytest.mark.parametrize(
    "field,value",
    [
        ("ts", None),
        ("ts", True),
        ("dur", None),
        ("dur", -3),
        ("dur", "5"),
        ("dur", 1e-30),
        ("stream", False),
        ("device", 1.5),
    ],
)
def test_bad_gpu_record_is_not_silently_repaired(trace_path, field, value):
    trace = json.loads(trace_path.read_text())
    event = trace["traceEvents"][0]
    dest = event["args"] if field in event["args"] else event
    if value is None:
        del dest[field]
    else:
        dest[field] = value
    trace_path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="event 0"):
        parse.load_rank(str(trace_path))
    assert not list(trace_path.parent.glob("*.npz"))


def profiler_step(step, ts, dur):
    return {
        "ph": "X",
        "cat": "user_annotation",
        "name": f"ProfilerStep#{step}",
        "ts": ts,
        "dur": dur,
        "tid": 1,
        "pid": 99,
    }


@pytest.mark.parametrize(
    "steps",
    [
        [profiler_step(2, 0, 150), profiler_step(2, 150, 100)],
        [profiler_step(1, 0, 150), profiler_step(2, 100, 100)],
        [profiler_step(1, 0, 0)],
    ],
)
def test_ambiguous_steps_cannot_select_a_window(trace_path, steps):
    trace = json.loads(trace_path.read_text())
    trace["traceEvents"].extend(steps)
    trace_path.write_text(json.dumps(trace))
    result = rank_analysis.analyze_path((str(trace_path), {}))
    assert "ProfilerStep" in result["error"]
    assert not list(trace_path.parent.glob("*.npz"))


@pytest.mark.parametrize("rank,world", [(False, 2), (3, 3), (-1, 3), (0, 1.0)])
def test_invalid_distribution_metadata_is_not_a_rank(trace_path, rank, world):
    trace = json.loads(trace_path.read_text())
    trace["distributedInfo"] = {"rank": rank, "world_size": world}
    trace_path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="rank|world_size"):
        parse.load_rank(str(trace_path))


def test_replacing_trace_with_same_mtime_and_size_invalidates_caches(trace_path):
    path = str(trace_path)
    rank_analysis.analyze_path((path, {}))
    stamp = trace_path.stat().st_mtime_ns
    replacement = trace_path.with_suffix(".new")
    replacement.write_text(trace_path.read_text().replace('"dur": 20', '"dur": 50'))
    os.utime(replacement, ns=(stamp, stamp))
    replacement.replace(trace_path)
    result = rank_analysis.analyze_path((path, {}))
    assert result["primary"]["window"]["wall_us"] == 50


def gpu_slice(ts, dur, stream=7, name="matmul", **args):
    return {
        "ph": "X",
        "cat": "kernel",
        "name": name,
        "ts": ts,
        "dur": dur,
        "pid": 0,
        "tid": stream,
        "args": {"stream": stream, "device": 0, **args},
    }


def write_rank(path, events, rank=0, world=1):
    path.write_text(
        json.dumps(
            {
                "distributedInfo": {"rank": rank, "world_size": world},
                "traceEvents": events,
            }
        )
    )


def test_clipped_events_keep_occupancy_without_full_work_rates(trace_path):
    events = [
        profiler_step(1, 100, 100),
        gpu_slice(90, 20, **{"External id": 42}),
        profiler_step(1, 50, 5)
        | {
            "cat": "cpu_op",
            "name": "aten::mm",
            "args": {"External id": 42, "flops": 1000000},
        },
        gpu_slice(
            180,
            40,
            8,
            "ncclDevKernel_AllReduce",
            **{"dtype": "float32", "Group size": 2, "In msg nelems": 1024},
        ),
        gpu_slice(190, 30, 9, "Memcpy HtoD", bytes=800) | {"cat": "gpu_memcpy"},
    ]
    write_rank(trace_path, events)
    result = rank_analysis.analyze_path((str(trace_path), {"no_cache": True}))
    assert result["outside_window_us"] == 30
    report = result["primary"]
    assert report["gpu_busy_us"] == 30 and report["conservation"]["ok"]
    assert report["kernels"]["tflops"] == {}
    assert sum(d["bytes"] for d in report["memcpy"].values()) == 0
    row = next(iter(report["comm_bw"].values()))["allreduce"]
    assert row["time_us"] == 20 and row["clipped_kernels"] == 1
    assert row["busbw_gbps"] is None


def test_ambiguous_launch_and_work_are_not_duplicated(trace_path):
    events = [
        gpu_slice(90, 20, correlation=7, **{"External id": 42}),
        gpu_slice(150, 20, correlation=8, **{"External id": 42}),
        profiler_step(1, 50, 5)
        | {
            "cat": "cpu_op",
            "name": "aten::mm",
            "args": {"External id": 42, "flops": 1000000},
        },
    ]
    for ts, corr in ((30, 7), (65, 7), (170, 8)):
        events.append(
            profiler_step(1, ts, 5)
            | {
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "args": {"correlation": corr},
            }
        )
    write_rank(trace_path, events)
    _, arr, _ = parse.load_rank(str(trace_path), use_cache=False)
    assert np.isnan(arr["g_launch_ts"]).all()
    assert np.isnan(arr["g_flops"]).all()


def test_global_step_envelope_uses_same_step_and_all_ranks(tmp_path):
    for rank, walls in enumerate(([100, 80], [90, 110])):
        events = [
            profiler_step(i + 1, i * 200, w) | {"pid": 100 + rank}
            for i, w in enumerate(walls)
        ]
        write_rank(
            tmp_path / f"rank{rank}.pt.trace.json",
            events + [gpu_slice(0, 20), gpu_slice(200, 40)],
            rank,
            2,
        )
    opts = {"no_cache": True, "jobs": 1}
    report = rank_analysis.load_run(str(tmp_path), opts)
    rows = report["coverage"]["aligned_steps"]
    assert [(r["wall_us"], r["slowest_ranks"]) for r in rows] == [
        (100, [0]),
        (110, [1]),
    ]
    second = tmp_path / "rank1.pt.trace.json"
    alias = tmp_path / "rank1-copy.pt.trace.json"
    alias.write_bytes(second.read_bytes())
    assert (
        rank_analysis.load_run(str(tmp_path), opts)["coverage"]["aligned_steps"] == []
    )
    alias.unlink()
    second.unlink()
    assert (
        rank_analysis.load_run(str(tmp_path), opts)["coverage"]["aligned_steps"] == []
    )


def flow(kind, stream, ts, identifier=42):
    return {
        "ph": kind,
        "cat": "dependency",
        "pid": 0,
        "tid": stream,
        "id": identifier,
        "ts": ts,
    }


def manifest_for(tmp_path, ranks, steps=(5,)):
    import hashlib

    traces = []
    for rank, events in enumerate(ranks):
        path = tmp_path / f"rank{rank}.pt.trace.json"
        write_rank(path, events, rank, len(ranks))
        traces.append(
            {
                "path": path.name,
                "rank": rank,
                "artifact_id": f"trace-{rank}",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return {
        "version": 1,
        "time_unit": "us",
        "steps": list(steps),
        "world_size": len(ranks),
        "traces": traces,
    }


def two_streams():
    return [
        profiler_step(5, 0, 100),
        gpu_slice(0, 30, 7),
        gpu_slice(30, 10, 7),
        gpu_slice(0, 20, 8),
        gpu_slice(50, 40, 8, "ncclDevKernel_AllReduce"),
        flow("s", 7, 40),
        flow("f", 8, 50),
    ]


def test_diagnose_uses_explicit_cross_stream_dependencies_and_local_clocks(tmp_path):
    from autoresearch.profile_analyzer.diagnosis import diagnose

    spec = manifest_for(
        tmp_path, [[profiler_step(5, 200, 80), gpu_slice(210, 50)], two_streams()]
    )
    report = diagnose(spec, tmp_path)
    assert diagnose(spec, tmp_path) == report
    step = report["steps"][0]
    assert step["wall_us"] == 100 and step["slowest_ranks"] == [1]
    assert step["rank_spread_us"] == 20
    slow = step["ranks"][1]
    chain = slow["critical_path"]
    assert chain["event_indices"] == [1, 2, 4]
    assert chain["work_us"] == 80 and chain["gap_us"] == 10
    assert chain["flow_edges"] == [[5, 6]]
    assert slow["buckets_us"]["comm_exposed"] == 40
    assert sum(chain["exposed_us"].values()) == 80
    assert slow["gpu_busy_us"] == 80
    assert not list(tmp_path.glob("*.npz"))


@pytest.mark.parametrize("fault", ["missing", "ambiguous", "backwards"])
def test_trace_does_not_invent_a_dependency_from_time_order(tmp_path, fault):
    from autoresearch.profile_analyzer.diagnosis import diagnose

    rows = two_streams()
    if fault == "missing":
        rows.pop()
    elif fault == "ambiguous":
        rows.append(rows[-1])
    else:
        rows[-1]["ts"] = 0
    spec = manifest_for(tmp_path, [rows])
    chain = diagnose(spec, tmp_path)["steps"][0]["ranks"][0]["critical_path"]
    assert chain["event_indices"] == [3, 4]
    assert chain["work_us"] == 60 and not chain["flow_edges"]
    assert chain["unresolved_flows"] == 1


@pytest.mark.parametrize("fault", ["overlap", "stream", "no_gpu"])
def test_missing_stream_evidence_prevents_a_critical_claim(tmp_path, fault):
    from autoresearch.profile_analyzer.diagnosis import diagnose

    rows = two_streams()
    if fault == "stream":
        del rows[2]["args"]["stream"]
    elif fault == "overlap":
        rows[2]["ts"] = 29
    else:
        rows = rows[:1]
    report = diagnose(manifest_for(tmp_path, [rows]), tmp_path)
    chain = report["steps"][0]["ranks"][0]["critical_path"]
    assert chain["status"] == "unknown" and chain["reason"]


@pytest.mark.parametrize(
    "fault",
    [
        "hash",
        "rank",
        "world",
        "step",
        "unit",
        "display",
        "reused",
        "missing",
        "duplicate",
        "bool",
    ],
)
def test_diagnose_revalidates_every_original_trace(tmp_path, fault):
    import hashlib

    from autoresearch.profile_analyzer.diagnosis import diagnose

    spec = manifest_for(tmp_path, [two_streams(), two_streams()])
    row = spec["traces"][1]
    path = tmp_path / row["path"]
    if fault == "hash":
        rank_analysis.analyze_path((str(path), {}))
        path.write_text(path.read_text().replace("matmul", "custom"))
    elif fault in ("rank", "world", "display"):
        data = json.loads(path.read_text())
        if fault == "display":
            data["cuda_graph_stream_compaction"] = {}
        else:
            data["distributedInfo"]["rank" if fault == "rank" else "world_size"] = (
                0 if fault == "rank" else 3
            )
        path.write_text(json.dumps(data))
        row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    elif fault == "step":
        spec["steps"] = [4]
    elif fault == "unit":
        spec["time_unit"] = "ns"
    elif fault == "missing":
        spec["traces"].pop()
    elif fault == "duplicate":
        row["rank"] = 0
    elif fault == "bool":
        row["rank"] = True
    else:
        row["artifact_id"] = "trace-0"
    with pytest.raises(ValueError):
        diagnose(spec, tmp_path)


def test_diagnose_cli_template_and_checksum_failure(tmp_path):
    folder = ROOT / ".agents/skills/llm-torch-profiler-analysis/templates"
    plan = folder / "trace-manifest.json"
    cmd = [sys.executable, "-m", "autoresearch.profile_analyzer", "diagnose"]
    result = subprocess.run(
        [*cmd, plan], cwd=ROOT, text=True, capture_output=True, check=True
    )
    slow = json.loads(result.stdout)["steps"][0]["ranks"][0]
    assert slow["gpu_busy_us"] == 90
    assert slow["critical_path"]["exposed_us"] == {
        "compute": 20,
        "comm_exposed": 55,
        "memcpy_exposed": 0,
    }
    raw = json.loads(plan.read_text())
    raw["traces"][0].update(path=str(folder / "rank0.pt.trace.json"), sha256="0" * 64)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(raw))
    result = subprocess.run([*cmd, bad], cwd=ROOT, text=True, capture_output=True)
    assert result.returncode == 1 and not result.stdout
    assert "SHA-256" in result.stderr and "Traceback" not in result.stderr


def test_diagnose_gzip_tied_slow_ranks_and_clipped_edges(tmp_path):
    import gzip
    import hashlib

    from autoresearch.profile_analyzer.diagnosis import diagnose

    events = [profiler_step(5, 10, 50), gpu_slice(0, 20), gpu_slice(15, 70, 8)]
    spec = manifest_for(tmp_path, [events, events])
    row = spec["traces"][0]
    path = tmp_path / row["path"]
    blob = gzip.compress(path.read_bytes())
    row.update(path="first.trace.json.gz", sha256=hashlib.sha256(blob).hexdigest())
    (tmp_path / row["path"]).write_bytes(blob)
    first = diagnose(spec, tmp_path)
    spec["traces"].reverse()
    reordered = diagnose(spec, tmp_path)
    # Manifests cover array order. Normalized analysis is independent of it.
    assert reordered.pop("manifest_sha256") != first.pop("manifest_sha256")
    assert reordered == first
    step = first["steps"][0]
    assert step["slowest_ranks"] == [0, 1]
    for result in step["ranks"]:
        assert result["critical_path"]["work_us"] == 45
        assert result["gpu_busy_us"] == 50


@pytest.mark.parametrize("field", ["pid", "tid", "id", "scope"])
def test_malformed_flow_ids_do_not_create_edges(tmp_path, field):
    from autoresearch.profile_analyzer.diagnosis import diagnose

    events = two_streams()
    events[-1][field] = []
    with pytest.raises(ValueError, match="event"):
        diagnose(manifest_for(tmp_path, [events]), tmp_path)


def test_findings_report_only_exposed_chain_time_on_the_slow_rank(tmp_path):
    from autoresearch.performance.findings import validate_findings
    from autoresearch.profile_analyzer.diagnosis import diagnose

    rows = two_streams()
    rows.append(gpu_slice(50, 4, 9))
    rows[4]["dur"] = 50
    plan = manifest_for(tmp_path, [[profiler_step(5, 0, 90), gpu_slice(0, 85)], rows])
    result = diagnose(plan, tmp_path)
    report = validate_findings(result["findings"])
    (finding,) = report["findings"]
    assert finding["duration_us"] == 46
    assert finding["rank"] == 1 and finding["source_artifact"] == "trace-1"
    assert finding["next_skill"] == "profile-collective-communication"
    assert finding["confidence"] == "low" and finding["critical_path"]
    assert result["steps"][0]["bottlenecks"][0]["falsifier"]


def test_unattributed_or_unobserved_time_is_not_a_kernel_finding(tmp_path):
    from autoresearch.profile_analyzer.diagnosis import diagnose

    rows = [profiler_step(5, 0, 2000), gpu_slice(0, 10)]
    plan = manifest_for(tmp_path, [rows])
    report = diagnose(plan, tmp_path)
    assert report["findings"]["findings"] == []
    assert report["steps"][0]["bottlenecks"][0]["status"] == "unknown"


def test_trace_finding_does_not_mislabel_hidden_communication(tmp_path):
    from autoresearch.profile_analyzer.diagnosis import diagnose

    rows = [
        profiler_step(5, 0, 100),
        gpu_slice(0, 100, 7),
        gpu_slice(0, 99, 8, "ncclDevKernel_AllReduce"),
    ]
    result = diagnose(manifest_for(tmp_path, [rows]), tmp_path)
    (finding,) = result["findings"]["findings"]
    assert finding["duration_us"] == 100
    assert finding["next_skill"] == "kernel-microbenchmark"


def test_dominant_host_stall_is_only_a_submission_hypothesis(tmp_path):
    from autoresearch.profile_analyzer.diagnosis import diagnose

    rows = [
        profiler_step(5, 0, 5000),
        profiler_step(5, 0, 4900) | {"cat": "python_function", "name": "gc.collect"},
        gpu_slice(4900, 100),
    ]
    result = diagnose(manifest_for(tmp_path, [rows]), tmp_path)
    (finding,) = result["findings"]["findings"]
    assert not finding["critical_path"]
    assert finding["duration_us"] == 4900


def test_equal_wall_buckets_do_not_break_ties_by_event_order(tmp_path):
    from autoresearch.profile_analyzer.diagnosis import diagnose

    rows = [
        profiler_step(5, 0, 100),
        gpu_slice(0, 50),
        gpu_slice(50, 50, 7, "ncclDevKernel_AllReduce"),
    ]
    result = diagnose(manifest_for(tmp_path, [rows]), tmp_path)
    assert result["steps"][0]["bottlenecks"][0]["reason"] == "tied_wall_buckets"
    assert not result["findings"]["findings"]


def test_bound_diagnosis_cannot_change_benchmark_or_replace_windows(tmp_path):
    folder = ROOT / ".agents/skills/compare-performance-runs/templates"
    cmd = [sys.executable, "-m", "autoresearch.workflow.benchmark"]
    for peak, expected in ((900, "accepted"), (1001, "rejected")):
        record = json.loads((folder / "benchmark-windows.json").read_text())
        record["arms"][0]["raw_metrics"]["windows"][0]["log"]["records"][0][
            "peak_bytes"
        ] = peak
        path = tmp_path / "benchmark.json"
        path.write_text(json.dumps(record))
        plain = json.loads(subprocess.check_output([*cmd, path], cwd=ROOT))
        report = json.loads(
            subprocess.check_output(
                [*cmd, path, "--profile", folder / "profile-binding.json"], cwd=ROOT
            )
        )
        diagnosis = report.pop("profiles")["baseline"]
        assert report == plain and report["decision"] == expected
        assert diagnosis["findings"]["findings"][0]["duration_us"] == 55


@pytest.mark.parametrize(
    "fault",
    [
        "arm",
        "workload",
        "config",
        "environment",
        "artifact_id",
        "digest",
        "world",
        "boundary",
        "repeat",
        "formal",
    ],
)
def test_profile_binding_rejects_stale_or_reused_evidence(
    tmp_path, monkeypatch, capsys, fault
):
    from autoresearch.workflow import benchmark

    folder = ROOT / ".agents/skills/compare-performance-runs/templates"
    data = json.loads((folder / "benchmark-windows.json").read_text())
    link = json.loads((folder / "profile-binding.json").read_text())
    link["manifest"] = str(folder / link["manifest"])
    if fault == "arm":
        link["arm_id"] = "candidate"
    elif fault == "workload":
        link["workload"]["dataset_revision"] = "other"
    elif fault == "config":
        link["config_hash"] = "f" * 64
    elif fault == "environment":
        link["environment"]["device_count"] = True
    elif fault == "artifact_id":
        data["arms"][0]["raw_metrics"]["windows"][0]["artifact_id"] = (
            "synthetic-trace-rank0"
        )
    elif fault == "digest":
        link["manifest_sha256"] = "b" * 64
    elif fault == "world":
        link["environment"]["device_count"] = 2
        for arm in data["arms"]:
            arm["environment"]["device_count"] = 2
            for window in arm["raw_metrics"]["windows"]:
                window["log"]["world_size"] = 2
                rows = window["log"]["records"]
                rows.append(rows[0] | {"rank": 1})
    elif fault == "boundary":
        link["boundary"] = "isolated_kernel"
    elif fault == "formal":
        data["measurement"]["profiler_enabled"] = True
    record = tmp_path / "record.json"
    profile = tmp_path / "profile.json"
    record.write_text(json.dumps(data))
    profile.write_text(json.dumps(link))
    args = ["--profile", str(profile)]
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", str(record), *args, *(args if fault == "repeat" else [])],
    )
    with pytest.raises(SystemExit) as error:
        benchmark.main()
    assert error.value.code == 1
    captured = capsys.readouterr()
    assert not captured.out and "Invalid benchmark" in captured.err


def test_distinct_arm_labels_cannot_recycle_identical_trace_bytes(tmp_path):
    from autoresearch.common.json_io import json_fingerprint, read_json
    from autoresearch.workflow.benchmark import validate
    from autoresearch.workflow.profile_review import review_profiles

    folder = ROOT / ".agents/skills/compare-performance-runs/templates"
    record = read_json(folder / "benchmark-windows.json")
    initial = folder / "profile-binding.json"
    candidate = read_json(initial)
    source = folder / candidate["manifest"]
    manifest = read_json(source)
    row = manifest["traces"][0]
    row["path"] = str(source.parent / row["path"])
    row["artifact_id"] = "new-label"
    candidate.update(
        arm_id="candidate",
        config_hash=record["arms"][1]["config_hash"],
        manifest="other.json",
        manifest_sha256=json_fingerprint(manifest),
    )
    (tmp_path / "other.json").write_text(json.dumps(manifest))
    alternate = tmp_path / "candidate.json"
    alternate.write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="Reused raw trace"):
        review_profiles(record, validate(record), [initial, alternate])
