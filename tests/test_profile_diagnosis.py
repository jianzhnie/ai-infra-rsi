"""Validate raw GPU dependency chains, resource hypotheses and benchmark bindings."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from profile_samples import gpu_slice, manifest_for, profiler_step, two_streams

pytest.importorskip("numpy")

from autoresearch.profile_analyzer import rank_analysis
from autoresearch.profile_analyzer.diagnosis import diagnose

ROOT = Path(__file__).resolve().parents[1]


def test_diagnose_uses_explicit_cross_stream_dependencies_and_local_clocks(tmp_path):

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
    assert (chain["start_us"], chain["end_us"]) == (0, 90)
    assert (slow["start_us"], slow["end_us"]) == (0, 100)
    assert chain["flow_edges"] == [[5, 6]]
    assert slow["buckets_us"]["comm_exposed"] == 40
    assert sum(chain["exposed_us"].values()) == 80
    assert slow["gpu_busy_us"] == 80
    assert not list(tmp_path.glob("*.npz"))


@pytest.mark.parametrize("fault", ["missing", "ambiguous", "backwards"])
def test_trace_does_not_invent_a_dependency_from_time_order(tmp_path, fault):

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

    events = two_streams()
    events[-1][field] = []
    with pytest.raises(ValueError, match="event"):
        diagnose(manifest_for(tmp_path, [events]), tmp_path)


def test_findings_report_only_exposed_chain_time_on_the_slow_rank(tmp_path):
    from autoresearch.performance.findings import validate_findings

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

    rows = [profiler_step(5, 0, 2000), gpu_slice(0, 10)]
    plan = manifest_for(tmp_path, [rows])
    report = diagnose(plan, tmp_path)
    assert report["findings"]["findings"] == []
    assert report["steps"][0]["bottlenecks"][0]["status"] == "unknown"


def test_trace_finding_does_not_mislabel_hidden_communication(tmp_path):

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


@pytest.mark.parametrize("copy", ["raw", "gzip", "formatted", "independent"])
def test_distinct_arm_labels_cannot_recycle_trace_events(tmp_path, copy):
    import gzip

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
    raw = (source.parent / row["path"]).read_bytes()
    events = json.loads(raw)
    if copy == "independent":
        events["traceEvents"][1]["dur"] -= 1
    if copy == "gzip":
        raw = gzip.compress(raw)
    elif copy != "raw":
        events["displayTimeUnit"] = "ns"
        raw = json.dumps(events, sort_keys=True, indent=4).encode()
    path = tmp_path / ("alt.trace.json.gz" if copy == "gzip" else "alt.trace.json")
    path.write_bytes(raw)
    row.update(
        path=path.name, sha256=hashlib.sha256(raw).hexdigest(), artifact_id="new-label"
    )
    candidate.update(
        arm_id="candidate",
        config_hash=record["arms"][1]["config_hash"],
        manifest="other.json",
        manifest_sha256=json_fingerprint(manifest),
    )
    (tmp_path / "other.json").write_text(json.dumps(manifest))
    alternate = tmp_path / "candidate.json"
    alternate.write_text(json.dumps(candidate))
    if copy == "independent":
        reports = review_profiles(record, validate(record), [initial, alternate])
        trace = reports["candidate"]["traces"][0]
        assert trace["events_sha256"] == json_fingerprint(events["traceEvents"])
        assert trace["sha256"] == row["sha256"]
        return
    with pytest.raises(ValueError, match="Reused raw trace"):
        review_profiles(record, validate(record), [initial, alternate])


def test_standalone_findings_cli_matches_diagnosis(tmp_path):
    plan = manifest_for(tmp_path, [two_streams()])
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(plan))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoresearch.profile_analyzer",
            "diagnose",
            path,
            "--findings-only",
        ],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == diagnose(plan, tmp_path)["findings"]


def test_declared_steps_cannot_reverse_the_original_timeline(tmp_path):
    rows = [
        profiler_step(5, 200, 100),
        profiler_step(6, 0, 100),
        gpu_slice(0, 10),
        gpu_slice(200, 20),
    ]
    with pytest.raises(ValueError, match="order"):
        diagnose(manifest_for(tmp_path, [rows], steps=(5, 6)), tmp_path)


def test_kernel_event_links_use_original_indices_and_local_chain(tmp_path):
    events = two_streams()
    spec = manifest_for(tmp_path, [events])
    base = {"case_id": "tail", "rank": 0, "step": 5, "name": "matmul"}
    spec["kernel_events"] = [base | {"event_index": 3}, base | {"event_index": 1}]
    report = diagnose(spec, tmp_path)
    off, on = report["kernel_events"]
    assert (off["duration_us"], off["stream"], off["on_observed_chain"]) == (
        20,
        8,
        False,
    )
    assert (on["duration_us"], on["stream"], on["on_observed_chain"]) == (30, 7, True)
    assert on["artifact_id"] == "trace-0"
    assert report["steps"][0]["ranks"][0]["critical_path"]["event_indices"] == [1, 2, 4]
    del events[2]["args"]["device"]
    uncertain = manifest_for(tmp_path, [events]) | {
        "kernel_events": [base | {"event_index": 1}]
    }
    assert (
        diagnose(uncertain, tmp_path)["kernel_events"][0]["on_observed_chain"] is None
    )


@pytest.mark.parametrize(
    "fault",
    [
        "bool",
        "name",
        "step",
        "rank",
        "missing",
        "duplicate",
        "partial",
        "stream",
        "host",
        "extra",
    ],
)
def test_declared_kernel_must_identify_one_in_step_gpu_event(tmp_path, fault):
    events = two_streams()
    target = {
        "case_id": "tail",
        "rank": 0,
        "step": 5,
        "name": "matmul",
        "event_index": 1,
    }
    if fault == "partial":
        events[1]["ts"] = -1
    elif fault == "stream":
        del events[1]["args"]["stream"]
    elif fault == "host":
        target.update(name="ProfilerStep#5", event_index=0)
    elif fault == "extra":
        target["duration_us"] = 999
    elif fault == "bool":
        target["event_index"] = True
    elif fault == "name":
        target["name"] = "mat"
    elif fault == "step":
        target["step"] = 6
    elif fault == "rank":
        target["rank"] = 1
    elif fault == "missing":
        target["event_index"] = 123
    spec = manifest_for(tmp_path, [events])
    spec["kernel_events"] = [target]
    if fault == "duplicate":
        spec["kernel_events"].append(target | {"case_id": "other"})
    with pytest.raises(ValueError):
        diagnose(spec, tmp_path)


def test_workflow_cross_checks_kernel_targets_with_gemm_cases(tmp_path):
    from workflow_samples import training_windows

    from autoresearch.common.json_io import json_fingerprint
    from autoresearch.workflow.benchmark import validate
    from autoresearch.workflow.microbenchmark_review import review_microbenchmark
    from autoresearch.workflow.profile_review import review_profiles

    folder = ROOT / ".agents/skills/kernel-microbenchmark/templates"
    record = training_windows()
    summary = validate(record)
    summary["profiles"] = review_profiles(
        record, summary, [folder / "profile-binding.json"]
    )
    result = review_microbenchmark(record, summary, folder / "binding.json")
    assert [e["event_index"] for e in result["profile_events"]["tail"]["baseline"]] == [
        1,
        3,
    ]
    source = json.loads((folder / "trace-manifest.json").read_text())
    source["traces"][0]["path"] = str(folder / source["traces"][0]["path"])
    source["kernel_events"][1]["case_id"] = "other"
    (tmp_path / "trace-manifest.json").write_text(json.dumps(source))
    link = json.loads((folder / "profile-binding.json").read_text())
    link["manifest_sha256"] = json_fingerprint(source)
    path = tmp_path / "binding.json"
    path.write_text(json.dumps(link))
    summary["profiles"] = review_profiles(record, summary, [path])
    with pytest.raises(ValueError, match="case"):
        review_microbenchmark(record, summary, folder / "binding.json")
