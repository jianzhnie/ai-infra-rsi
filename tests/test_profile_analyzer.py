"""Behavior regressions for local profiler analysis and trace caches."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from profile_samples import gpu_slice, profiler_step, write_rank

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


@pytest.mark.parametrize("stream", [True, False])
def test_rank_analysis_rejects_display_lanes_before_caching(trace_path, stream):
    from autoresearch.profile_analyzer.replay_lanes import compact_trace

    trace = json.loads(trace_path.read_text())
    trace["traceEvents"][0]["tid"] = 7
    display, _ = compact_trace(trace)
    trace_path.write_text(json.dumps(display))
    result = rank_analysis.analyze_path((str(trace_path), {"stream": stream}))
    assert "display copy" in result["error"]
    assert "primary" not in result
    assert not list(trace_path.parent.glob("*.pa2.*"))


def test_broken_deflate_in_parse_cache_is_rebuilt_from_source(trace_path):
    path = str(trace_path)
    parse.load_rank(path)
    target = next(trace_path.parent.glob("*.npz"))
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("meta.npy", b"metadata")
    content = bytearray(target.read_bytes())
    # The first block uses the reserved DEFLATE type. The ZIP directory is valid.
    content[content.index(b"meta.npy") + len(b"meta.npy")] = 7
    target.write_bytes(content)
    _, arrays, from_cache = parse.load_rank(path)
    assert not from_cache and arrays["g_dur"].tolist() == [20]
    assert parse.load_rank(path)[2]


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


@pytest.mark.parametrize(
    "fault",
    [
        "topology",
        "bandwidth",
        "peer",
        "dtype",
        "mixed_sizes",
        "mixed_peers",
        "invalid_peer",
        "outside_world",
        "net_missing",
        "net_explicit",
        "complete",
    ],
)
def test_pp_estimates_require_original_sizes_peers_and_link(trace_path, fault):
    args = {
        "Collective name": "send",
        "Dst Rank": 1,
        "In msg nelems": 1000,
        "dtype": "float32",
    }
    if fault == "peer":
        del args["Dst Rank"]
    if fault == "invalid_peer":
        args["Dst Rank"] = True
    if fault == "outside_world":
        args["Dst Rank"] = 4
    if fault == "dtype":
        del args["dtype"]
    op = {
        "ph": "X",
        "cat": "cpu_op",
        "name": "record_param_comms",
        "tid": 11,
        "ts": 2,
        "dur": 1,
        "args": args,
    }
    events = [profiler_step(1, 0, 100), op]
    if fault in ("mixed_sizes", "mixed_peers"):
        alt = args | (
            {"dtype": "unknown"} if fault == "mixed_sizes" else {"Dst Rank": 2}
        )
        events.append(op | {"ts": 3, "args": alt})
    events.extend(
        [
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "ts": 5,
                "dur": 1,
                "tid": 11,
                "args": {"correlation": 7},
            },
            gpu_slice(
                10,
                20,
                name="ncclDevKernel_SendRecv",
                correlation=7,
                **{
                    "Process Group Description": "PIPELINE_MODEL_PARALLEL_GROUP",
                    "Process Group Ranks": "[0,1]",
                    "Group size": 2,
                },
            ),
        ]
    )
    write_rank(trace_path, events, world=4)
    opts = {"no_cache": True}
    cross_node = fault in ("net_missing", "net_explicit")
    if fault != "topology":
        opts["gpus_per_node"] = 1 if cross_node else 4
    if fault != "bandwidth":
        opts["nvlink_gbps"] = 2.0
    if fault == "net_explicit":
        opts["net_gbps"] = 2.0
    primary = rank_analysis.analyze_path((str(trace_path), opts))["primary"]
    bw = next(iter(primary["comm_bw"]["PP"].values()))
    timing = primary["p2p"]
    assert timing["kernel_us"] == 20
    assert bw["placement"] == (
        "unknown"
        if fault == "topology"
        else "inter-node"
        if cross_node
        else "intra-node"
    )
    if fault in ("complete", "net_explicit"):
        assert timing["transfer_est_us"] == 2
        assert timing["wait_est_us"] == 18
        assert timing["unestimated_kernel_us"] == 0
        if fault == "net_explicit":
            assert bw["nominal_gbps"] == 2.0
    else:
        assert timing["wait_est_us"] == timing["transfer_est_us"] == 0
        assert timing["unestimated_kernel_us"] == 20
        assert timing["by_peer"] == []
        if fault == "net_missing":
            assert bw["nominal_gbps"] is None
    assert timing["bytes_unknown_kernel_us"] == (
        20 if fault in ("dtype", "mixed_sizes") else 0
    )


@pytest.mark.parametrize(
    "option, value",
    [
        ("--gpus-per-node", "0"),
        ("--link-bw", "nvlink=nan"),
        ("--link-bw", "net=-1"),
        ("--link-bw", "nvlink=50,nvlink=60"),
        ("--link-bw", "other=10"),
        ("--link-bw", "net=x"),
        ("--peak-tflops", "inf"),
    ],
)
def test_invalid_hardware_overrides_are_cli_errors(trace_path, option, value, capsys):
    from autoresearch.profile_analyzer import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(["comm", "--profile-dir", str(trace_path), option, value, "--json"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert option in captured.err and not captured.out


@pytest.mark.parametrize(
    "members, world",
    [
        ("[0]", 2),
        ("[0,0]", 2),
        ("[0,False]", 2),
        ("[0,1.5]", 2),
        ("[0,2]", 2),
        ("[1,2]", 3),
    ],
)
def test_invalid_process_group_cannot_establish_placement(trace_path, members, world):
    write_rank(
        trace_path,
        [
            gpu_slice(
                10,
                20,
                name="ncclDevKernel_AllReduce",
                **{
                    "Process Group Description": "TENSOR_MODEL_PARALLEL_GROUP",
                    "Process Group Ranks": members,
                    "Group size": 2,
                },
            ),
        ],
        world=world,
    )
    result = rank_analysis.analyze_path((str(trace_path), {"gpus_per_node": 2}))
    detail = next(iter(result["primary"]["comm_bw"].values()))
    assert next(iter(detail.values()))["placement"] == "unknown"


def memory_sample(device, ts, allocated, reserved):
    return {
        "ph": "i",
        "cat": "cpu_instant_event",
        "name": "[memory]",
        "ts": ts,
        "args": {
            "Device Type": 1,
            "Device Id": device,
            "Total Allocated": allocated << 30,
            "Total Reserved": reserved << 30,
        },
    }


def test_rank_memory_does_not_borrow_another_device_or_capacity(trace_path):
    trace = {
        "deviceProperties": [
            {"id": 0, "name": "other", "totalGlobalMem": 32 << 30},
            {"id": 1, "name": "selected", "totalGlobalMem": 16 << 30},
        ],
        "traceEvents": [
            profiler_step(1, 100, 100),
            gpu_slice(100, 70, device=1),
            memory_sample(0, 125, 18, 20),
        ],
    }
    trace_path.write_text(json.dumps(trace))
    result = rank_analysis.analyze_path((str(trace_path), {}))
    memory = result["primary"]["memory"]
    assert not memory["has_memory_events"]
    assert result["device"]["name"] == "selected"
    assert memory["device_total_gib"] == 16
    assert "peak_allocated_gib" not in memory
    assert result["v1"]["peak_reserved_gib"] is None
    trace["traceEvents"].append(memory_sample(1, 140, 3, 4))
    trace_path.write_text(json.dumps(trace))
    result = rank_analysis.analyze_path((str(trace_path), {}))
    assert result["v1"]["peak_reserved_gib"] == 4
    assert result["primary"]["memory"]["allocator_unreserved_gib"] == 12
    trace["deviceProperties"].pop()
    trace_path.write_text(json.dumps(trace))
    result = rank_analysis.analyze_path((str(trace_path), {}))
    assert result["primary"]["memory"]["device_total_gib"] is None
    assert result["v1"]["allocator_unreserved_gib"] is None


def test_memory_cli_separates_adjacent_steps_and_unobserved_bins(trace_path, capsys):
    from autoresearch.profile_analyzer import cli

    write_rank(
        trace_path,
        [
            profiler_step(1, 100, 100),
            gpu_slice(100, 70),
            memory_sample(0, 100, 3, 6),
            memory_sample(0, 110, 1, 4),
            profiler_step(2, 200, 100),
            memory_sample(0, 200, 8, 9),
        ],
    )
    cmd = ["memory", "0", "--profile-dir", str(trace_path), "--jobs", "1", "--json"]
    assert cli.main([*cmd, "--step", "1", "--bins", "2"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["summary"]["peak_allocated_gib"] == 3
    assert result["summary"]["trace_peak_allocated_gib"] == 8
    first, gap = result["timeline"]
    assert first["max_alloc_gib"] == 3 and first["samples"] == 2
    assert gap["samples"] == 0 and gap["max_alloc_gib"] is None
    assert gap["max_reserved_gib"] is None
    assert cli.main([*cmd, "--step", "2", "--bins", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["timeline"][0]["samples"] == 1
    assert result["summary"]["peak_allocated_gib"] == 8
    with pytest.raises(SystemExit) as exc:
        cli.main([*cmd, "--bins", "0"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("Device Id", False),
        ("Total Allocated", None),
        ("Total Reserved", -1),
        ("Total Allocated", True),
    ],
)
def test_malformed_memory_measurement_cannot_turn_into_zero(trace_path, field, value):
    event = memory_sample(0, 110, 1, 2)
    event["args"][field] = value
    write_rank(trace_path, [gpu_slice(100, 50), event])
    with pytest.raises(ValueError, match=field):
        parse.load_rank(str(trace_path))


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
    import hashlib

    from autoresearch.common.json_io import json_fingerprint
    from autoresearch.profile_analyzer import trace_io

    monkeypatch.setattr(trace_io, "STREAM_CHUNK", chunk)
    path = tmp_path / "rank0.pt.trace.json.gz"
    raw = '{"scale": 123.45e-2, "traceEvents": [{"name":"算子"}, {}], "rank": 11}'
    path.write_bytes(gzip.compress(raw.encode()))
    top = {}
    digest = hashlib.sha256()
    events = list(parse.iter_trace(path, top, event_digest=digest))
    assert events == [{"name": "算子"}, {}]
    assert digest.hexdigest() == json_fingerprint(events)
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


def test_different_primary_steps_are_not_averaged_together(tmp_path):
    for rank in range(2):
        rows = [
            profiler_step(5, 0, 100),
            gpu_slice(10, 20, 8, "ncclDevKernel_AllReduce"),
        ]
        if rank:
            rows.extend(
                [
                    profiler_step(6, 100, 100),
                    gpu_slice(130, 50, 8, "ncclDevKernel_AllReduce"),
                ]
            )
        write_rank(tmp_path / f"rank{rank}.pt.trace.json", rows, rank, 2)
    options = {"jobs": 1, "no_cache": True}
    mixed = rank_analysis.run_json(rank_analysis.load_run(str(tmp_path), options))
    assert mixed["comm_by_dim"] == []
    assert len(mixed["ranks"]) == 2
    assert mixed["coverage"]["aligned_steps"][0]["step"] == "ProfilerStep#5"
    matched = rank_analysis.run_json(
        rank_analysis.load_run(str(tmp_path), options | {"step": "5"})
    )
    assert matched["comm_by_dim"][0]["sum_us"] == 20


@pytest.mark.parametrize("change", ["duration", "missing", "shape", "metadata"])
def test_readable_but_inconsistent_parse_cache_is_rebuilt(trace_path, tmp_path, change):
    cache = tmp_path / "cache"
    path = str(trace_path)
    parse.load_rank(path, cache_dir=cache)
    target = next(cache.glob("*.npz"))
    with np.load(target, allow_pickle=False) as data:
        stored = dict(data)
    if change == "duration":
        stored["g_dur"][0] += 200
    elif change == "shape":
        stored["g_ts"] = stored["g_ts"].reshape((1, 1))
    elif change == "metadata":
        meta = json.loads(str(stored["meta"]))
        meta["kernel_names"] = ["wrong"]
        stored["meta"] = np.array(json.dumps(meta))
    else:
        del stored["g_dev"]
    np.savez(target, **stored)
    meta, arrays, cached = parse.load_rank(path, cache_dir=cache)
    assert not cached
    assert arrays["g_dur"].tolist() == [20]
    assert meta["kernel_names"] == ["matmul"]
    assert parse.load_rank(path, cache_dir=cache)[2]


@pytest.mark.parametrize("change", ["duration", "empty", "duplicate_key", "nonfinite"])
def test_analysis_cache_must_preserve_the_saved_measurements(
    trace_path, tmp_path, change
):
    cache = tmp_path / "cache"
    request = str(trace_path), {"cache_dir": str(cache)}
    first = rank_analysis.analyze_path(request)
    target = next(cache.glob("*.analysis.json"))
    data = json.loads(target.read_text())
    if change == "duration":
        data["primary"]["window"]["wall_us"] = 222
    elif change == "empty":
        del data["primary"]
    elif change == "nonfinite":
        data["primary"]["window"]["wall_us"] = float("inf")
    text = json.dumps(data)
    if change == "duplicate_key":
        text = '{"rank":1,' + text[1:]
    target.write_text(text)
    result = rank_analysis.analyze_path(request)
    assert not result["cache"]["analysis_from_cache"]
    assert result["cache"]["parse_from_cache"]
    assert result["primary"]["window"] == first["primary"]["window"]
    assert rank_analysis.analyze_path(request)["cache"]["analysis_from_cache"]


def test_cached_analysis_does_not_override_filename_rank(trace_path):
    other = trace_path.with_name("rank7.pt.trace.json")
    other.hardlink_to(trace_path)
    source = rank_analysis.analyze_path((str(trace_path), {}))
    assert source["rank"] == 0
    suffix = rank_analysis.ANALYSIS_SUFFIX
    Path(str(other) + suffix).write_bytes(Path(str(trace_path) + suffix).read_bytes())
    result = rank_analysis.analyze_path((str(other), {}))
    assert not result["cache"]["analysis_from_cache"]
    assert result["rank"] == result["coords"]["rank"] == 7
