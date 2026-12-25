"""Offline migration contracts and CLI regression tests."""

import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from autoresearch import ascend_migration as m

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".agents/skills"


def task_dir(skill):
    if skill in {
        "algorithm-extraction",
        "reference-implementation",
        "kernel-correctness",
        "backward-validation",
    }:
        return SKILLS / "define-accelerator-reference/references" / skill
    owner = {
        "pytorch-to-ascend": "port-framework-to-ascend",
        "performance-regression": "compare-performance-runs",
    }
    return SKILLS / owner.get(skill, skill)


def config(skill):
    return json.loads((task_dir(skill) / "templates/config.json").read_text())


@pytest.mark.parametrize("skill", sorted(m.TASKS))
def test_templates(skill, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "test")
    folder = task_dir(skill)
    owner = folder if folder.parent == SKILLS else folder.parent.parent
    entry = (owner / "SKILL.md").read_text()
    index = (SKILLS / "port-infra-to-ascend/references/acceptance.md").read_text()
    assert index.count(f"| [{skill}](") == 1
    if folder == owner:
        assert f"autoresearch.ascend_migration {skill} case.json" in entry
    if owner.name != skill:
        assert not (SKILLS / skill).exists()
        prefix = folder.relative_to(owner)
        for resource in (
            "references/guide.md",
            "templates/config.json",
            "templates/acceptance.md",
        ):
            assert f"]({prefix / resource})" in entry

    for file in ("references/guide.md", "templates/acceptance.md"):
        assert (folder / file).read_text().strip()
    result = m.run(skill, config(skill))
    assert result["skill"] == skill
    expected = (
        "not_run"
        if skill in {"ascend-capability-check", "migration-report"}
        else "passed"
    )
    assert result["status"] == expected
    assert len(result["input_sha256"]) == 64


@pytest.mark.parametrize(
    "skill,change",
    [
        ("gpu-dependency-audit", {"root": ""}),
        ("ascend-environment-check", {"unexpected": 0}),
        ("ascend-capability-check", {"device": -1}),
        ("algorithm-extraction", {"function": "missing"}),
        ("reference-implementation", {"keep": [False, False]}),
        ("pytorch-to-ascend", {"source": "if ("}),
        ("triton-to-ascend", {"tile": 0}),
        ("cuda-to-ascendc", {"reserved": 1024}),
        ("nccl-to-hccl", {"send": [[1, 2]]}),
        (
            "shmem-migration",
            {"events": [{"event": "write", "buffer": "x", "generation": -1}]},
        ),
        ("kernel-correctness", {"actual": [float("nan"), 1]}),
        ("backward-validation", {"actual": {"dx": [1, 3]}}),
        ("distributed-validation", {"recv": [[True]]}),
        ("ascend-profiling", {"ranks": {"0": {"compute": [[2, 1]], "comm": []}}}),
        ("kernel-autotuning", {"budget": 1}),
        ("performance-regression", {"baseline": [0, 0, 0]}),
        ("migration-report", {"required": []}),
    ],
)
def test_invalid(skill, change, monkeypatch):
    monkeypatch.chdir(ROOT)
    with pytest.raises((ValueError, TypeError, SyntaxError)):
        m.run(skill, config(skill) | change)


def test_static_source(tmp_path):
    source = '# torch.cuda.Stream()\ndef f(x):\n    print("设备",torch.cuda.Stream())\n    return x.cuda()\n'
    path = tmp_path / "example.py"
    path.write_text(source)
    assert m.audit(str(tmp_path))["files"] == 1
    assert "x.cuda" in m.extract(path, "f")["calls"]
    result = m.patch(source)
    assert result["edits"] == 1
    assert result["proposed"] == source.replace(",torch.cuda", ",torch.npu")
    assert path.read_text() == source


def test_boundary():
    assert m.grid(0, 8, 2)["grid"] == 0
    assert m.grid(8, 8, 4)["last"] == 8
    assert m.tiling(65, 4, 1024, 256, 6, 2, 16)["used"] == 1024
    assert m.reference("rmsnorm", x=[0], weight=[1], eps=1e-6)["output"] == [0]
    assert (
        m.reference("attention", logits=[1000, 1000], values=[2, 8], keep=[True, True])[
            "output"
        ]
        == 5
    )
    assert m.splits([[1, 2], [0, 1]], 4)["offsets"] == [[0, 4], [0, 8]]
    assert m.compare([0], [0.5], 0.5, 0)["status"] == "passed"
    assert m.backward({"dx": [1]}, {"dx": [0]}, 0, 0)["status"] == "failed"
    assert m.distributed([[0]], [[0]], [[]], [[]])["status"] == "passed"
    assert m.distributed([[1]], [[0]], [[]], [[]])["status"] == "failed"
    assert m.distributed([[1]], [[1]], [["a", "b"]], [["a", "a"]])["bad_ranks"] == [0]


def test_lifetime():
    events = config("shmem-migration")["events"]
    assert m.protocol("push", events * 2)["status"] == "failed"
    assert m.protocol("push", events[:-1])["status"] == "failed"
    assert m.protocol("push", events[:2] + events[-1:])["status"] == "failed"
    assert (
        m.protocol("push", events + [e | {"generation": 1} for e in events])["status"]
        == "passed"
    )
    pull = [
        dict(e, event=t)
        for e, t in zip(
            events[:5], ["write", "notify", "read_done", "ack", "reuse"], strict=True
        )
    ]
    assert m.protocol("pull", pull)["status"] == "passed"


def test_performance():
    skill = "ascend-profiling"
    assert m.run(skill, config(skill))["ranks"]["0"] == {
        "compute": 5,
        "comm": 5,
        "overlap": 2,
        "exposed": 3,
    }
    cases = config("kernel-autotuning")["candidates"]
    assert m.tune(2, 1024, cases)["ranking"] == [(3, "tile64")]
    assert m.tune(2, 1023, cases)["status"] == "failed"
    assert m.regression([10] * 3, [9] * 3, "higher", 10)["status"] == "passed"
    assert m.regression([10] * 3, [9] * 3, "higher", 9)["status"] == "failed"


@pytest.mark.parametrize("value,code", [(1, 0), (12, 1)])
def test_cli_report(tmp_path, monkeypatch, capsys, value, code):
    name = "kernel-correctness"

    def invoke(skill, data, *flags):
        path = tmp_path / "input.json"
        path.write_text(json.dumps(data))
        monkeypatch.setattr(sys, "argv", ["migration", skill, str(path), *flags])
        rc = m.main()
        return rc, capsys.readouterr()

    rc, out = invoke(name, config(name) | {"actual": [value, 2]})
    assert rc == code
    evidence = tmp_path / "result.json"
    evidence.write_text(out.out)
    task = config("migration-report")
    assert invoke("migration-report", task)[0] == 2
    task["results"] = {name: str(evidence)}
    rc, out = invoke("migration-report", task, "--markdown")
    assert rc == code and name in out.out
    rc, out = invoke("migration-report", task | {"revision": "other"})
    assert rc == 1 and "unmatched" in out.err


def test_bounded_trials(monkeypatch):
    ticks = iter(range(0, 6_000_000, 1_000_000))
    monkeypatch.setattr(time, "perf_counter_ns", lambda: next(ticks))
    built = []
    calls = []

    def build(name):
        built.append(name)

        def kernel():
            calls.append(name)
            return 1 if name == "bad" else 2

        return kernel

    class Memory:
        def reset(self):
            self.value = 32

        def peak(self):
            return self.value

    params = {
        "build": build,
        "verify": lambda x: x == 2,
        "synchronize": lambda: None,
        "memory": Memory(),
        "budget": 2,
        "max_bytes": 32,
        "warmup": 1,
        "repeat": 3,
    }
    with pytest.raises(ValueError):
        m.benchmark_candidates(["a", "b", "c"], **params)
    assert not built
    samples = m.benchmark_candidates(["bad", "ok"], **params)
    assert calls == ["bad"] + ["ok"] * 5
    assert m.run("kernel-autotuning", samples)["ranking"] == [(1.0, "ok")]


def test_environment_missing(monkeypatch):
    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert m.environment()["status"] == "not_run"


def test_reject_empty_input():
    with pytest.raises(ValueError):
        m.run("ascend-environment-check", [])


def test_probe_identity_even_when_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    skill = "ascend-capability-check"
    result = m.run(skill, config(skill))
    assert result["status"] == "not_run"
    assert (result["device"], result["dtype"], result["backward"]) == (
        0,
        "float32",
        True,
    )


def test_hccl_requires_explicit_launch(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    skill = "nccl-to-hccl"
    plan = m.run(skill, config(skill))
    assert plan["mode"] == "plan"
    assert plan["send_elements"] == [[4, 8], [0, 4]]
    assert plan["send_offsets"] == [[0, 4], [0, 0]]
    assert plan["offsets"] == [[0, 4], [0, 8]]
    missing = m.run(skill, config(skill) | {"mode": "hccl"})
    assert missing["status"] == "not_run"
    assert "torchrun" in missing["reason"]
    with pytest.raises(ValueError, match="mode"):
        m.run(skill, config(skill) | {"mode": "other"})


def test_distributed_locates_both_failures():
    result = m.distributed(
        [[0, 1], [0, 0]], [[0, 0], [2, 0]], [[], ["a", "b"]], [[], ["a", "a"]]
    )
    assert result["status"] == "failed"
    assert result["count_mismatches"] == [
        {"src": 0, "dst": 1, "expected": 1, "actual": 2}
    ]
    assert result["slot_mismatches"] == [
        {"rank": 1, "missing": {"b": 1}, "extra": {"a": 1}}
    ]


def test_report_pinned_cases(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    skill = "kernel-correctness"
    cases = []
    for name, actual in [("good", [1, 2]), ("bad", [10, 2])]:
        data = config(skill) | {"actual": actual}
        Path(name).write_text(json.dumps(data, indent=2))
        Path(name + ".json").write_text(json.dumps(m.run(skill, data)))
        cases.append({"id": name, "skill": skill, "config": name})
    with pytest.raises(ValueError, match="unmatched"):
        m.report("example", cases, {"bad": "good.json"})
    with pytest.raises(ValueError, match="duplicate"):
        m.report("example", [cases[0]] * 2, {})
    with pytest.raises(ValueError, match="revision"):
        m.report("other", cases, {})
    result = m.report("example", cases, {"good": "good.json"})
    assert result["status"] == "not_run"
    assert [c["status"] for c in result["checks"]] == ["passed", "not_run"]
    assert result["checks"][1]["reason"] == "missing evidence"
    result = m.report("example", cases, {"bad": "bad.json"})
    assert result["status"] == "failed"
    assert "bad.json" in result["markdown"]


def test_report_missing_probe_reason(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    name = "ascend-capability-check"
    missing = m.run(name, config(name))
    path = tmp_path / "no|torch.json"
    path.write_text(json.dumps(missing))
    report = m.report("example", [name], {name: str(path)})
    assert report["status"] == "not_run"
    assert missing["reason"] in report["markdown"]
    assert r"no\|torch" in report["markdown"]


def test_hccl_payload_order_and_empty_rank():
    from autoresearch.ascend.hccl_exchange import payload_ids

    send = [[1, 2, 0], [1, 0, 0], [0, 0, 0]]
    assert payload_ids(send, 2, 0) == ([0, 1, 2, 3, 4, 5], [0, 1, 6, 7])
    assert payload_ids(send, 2, 1) == ([6, 7], [2, 3, 4, 5])
    assert payload_ids(send, 2, 2) == ([], [])


@pytest.mark.parametrize("send", [[[1]], [[0, 0], [0, 0]], [[1, 2**20], [0, 1]]])
def test_hccl_bounds_before_device_access(send):
    with pytest.raises(ValueError, match="total elements"):
        m.splits(send, 1, mode="hccl")


def test_hccl_world_size_mismatch(monkeypatch):
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.setenv(key, "1")
    with pytest.raises(ValueError, match="worker"):
        m.splits([[1, 2], [0, 1]], 4, mode="hccl")


def test_report_rejects_offline_plan_as_live_evidence(tmp_path):
    name = "nccl-to-hccl"
    live = SKILLS / name / "templates/hccl.json"
    data = json.loads(live.read_text())
    assert data["mode"] == "hccl"
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(m.run(name, data | {"mode": "plan"})))
    required = [{"id": "two", "skill": name, "config": str(live)}]
    with pytest.raises(ValueError, match="unmatched"):
        m.report("example", required, {"two": str(path)})


def test_single_node_report_requires_exchange_evidence(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    name = "nccl-to-hccl"
    live = SKILLS / name / "templates/hccl.json"
    result = m.run(name, json.loads(live.read_text()))
    result["status"] = "passed"
    output = tmp_path / "incomplete.json"
    output.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="incomplete HCCL"):
        m.report(
            "example",
            [{"id": "pair", "skill": name, "config": str(live)}],
            {"pair": str(output)},
        )


def test_report_duplicate_status_is_invalid(tmp_path):
    evidence = tmp_path / "bad.json"
    name = "kernel-correctness"
    row = m.run(name, config(name))
    evidence.write_text('{"status":"failed",' + json.dumps(row)[1:])
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        m.report("example", [name], {name: str(evidence)})


def test_cases_template_keeps_unmeasured_hccl_visible(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    manifest = json.loads(
        (SKILLS / "migration-report/templates/cases.json").read_text()
    )
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(m.run("nccl-to-hccl", config("nccl-to-hccl"))))
    manifest["results"]["plan"] = str(plan)
    result = m.run("migration-report", manifest)
    assert result["status"] == "not_run"
    assert [(c["id"], c["pinned"], c["status"]) for c in result["checks"]] == [
        ("plan", True, "passed"),
        ("pair", True, "not_run"),
    ]


def test_multinode_worker_uses_global_row_and_local_device(monkeypatch):
    for key, value in {
        "RANK": "2",
        "WORLD_SIZE": "4",
        "LOCAL_RANK": "0",
        "LOCAL_WORLD_SIZE": "2",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setitem(sys.modules, "torch", None)
    send = [[1] * 4 for _ in range(4)]
    result = m.splits(send, 8, mode="hccl", nodes=2)
    assert result["status"] == "not_run"
    assert "torch" in result["reason"]
    with pytest.raises(ValueError, match="worker"):
        m.splits(send, 8, mode="hccl")
    monkeypatch.setenv("LOCAL_RANK", "1")
    with pytest.raises(ValueError, match="worker"):
        m.splits(send, 8, mode="hccl", nodes=2)


def test_cross_node_plan_requires_remote_traffic():
    with pytest.raises(ValueError, match="cross-node"):
        m.splits([[1, 0], [0, 1]], 8, mode="hccl", nodes=2)
    with pytest.raises(ValueError, match="nodes"):
        m.splits([[1, 2], [0, 1]], 8, mode="hccl", nodes=3)


def test_moe_times_use_per_step_slowest_worker():
    from autoresearch.ascend.moe_forward import summarize_times

    metrics = summarize_times([[1000, 2000, 1000], [3000, 1000, 1000]], 6)
    assert metrics["step_ms"] == [3, 2, 1]
    assert metrics["p50_ms"] == 2
    assert metrics["p99_ms"] == pytest.approx(2.98)
    assert metrics["tokens_per_second"] == 3000
    with pytest.raises(ValueError):
        summarize_times([[1000, 0, 10]], 1)
    with pytest.raises(ValueError):
        summarize_times([[1, 2, 3], [1, 2]], 1)


@pytest.mark.parametrize("template", ["multinode", "empty-rank", "hotspot16"])
def test_multinode_templates_require_torchrun(template, monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    data = json.loads((SKILLS / f"nccl-to-hccl/templates/{template}.json").read_text())
    result = m.run("nccl-to-hccl", data)
    assert result["nodes"] == 2
    assert result["cross_node_rows"] == (7 if template == "empty-rank" else 2048)
    assert result["status"] == "not_run"
    assert "--standalone" not in result["reason"]


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "plan"},
        {"hidden": 2048},
        {"send": [[1, 2], [1, 1]]},
        {"send": [[3, 1], [1, 1]]},
        {"send": [[0, 0], [1, 1]]},
        {"send": [[1, 1, 0]] * 3},
        {"moe": {"warmup": 2}},
    ],
)
def test_moe_rejects_invalid_workload(change, monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    data = json.loads((SKILLS / "nccl-to-hccl/templates/multinode.json").read_text())
    data["nodes"] = 1
    with pytest.raises(ValueError):
        m.run("nccl-to-hccl", data | change)


@pytest.mark.parametrize(
    "field,value",
    [
        ("steps", 2),
        ("steps", 10001),
        ("warmup", False),
        ("soak_seconds", -1),
        ("soak_seconds", 86401),
        ("max_growth_bytes", -1),
    ],
)
def test_moe_bounds(field, value):
    data = json.loads((SKILLS / "nccl-to-hccl/templates/multinode.json").read_text())
    data["moe"][field] = value
    with pytest.raises(ValueError, match=field):
        m.run("nccl-to-hccl", data)


def test_moe_execution_is_explicit(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    data = json.loads((SKILLS / "nccl-to-hccl/templates/multinode.json").read_text())
    for mode in ("eager", "graph", "graph_counter"):
        data["moe"]["execution"] = mode
        result = m.run("nccl-to-hccl", data)
        assert result["status"] == "not_run"
        assert result["moe"]["execution"] == mode
    data["moe"]["execution"] = "auto"
    with pytest.raises(ValueError, match="execution"):
        m.run("nccl-to-hccl", data)


def test_pinned_report_refuses_incomplete_moe_result(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    config_path = SKILLS / "nccl-to-hccl/templates/multinode.json"
    case = {"id": "soak", "skill": "nccl-to-hccl", "config": str(config_path)}
    result = m.run(case["skill"], json.loads(config_path.read_text()))
    result["status"] = "passed"
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="incomplete"):
        m.report("example", [case], {"soak": str(path)})


def synthetic_exchange():
    """Construct a four-rank receipt on CPU, without entering the HCCL path."""
    workload = {"nodes": 2, "send": [[8] * 4 for _ in range(4)], "hidden": 128}
    opts = {"warmup": 3, "steps": 10, "soak_seconds": 3, "max_growth_bytes": 1048576}
    config = dict(workload, revision="synthetic", mode="hccl", moe=opts)
    plan = m.splits(**workload)
    # Step maxima are 0.1..1.0 ms in rotated order. The last rank changes
    # every step, so averaging ranks or taking one worker fails the oracle.
    maxima = [100 * (1 + (i + 2) % 10) for i in range(10)]
    times = [
        [value - (rank - i) % 4 for i, value in enumerate(maxima)] for rank in range(4)
    ]
    result = {
        **plan,
        **config,
        "skill": "nccl-to-hccl",
        "input_sha256": m.input_digest(config),
        "world_size": 4,
        "dtype": "int32",
        "observed_recv": [row[:] for row in plan["recv"]],
        "status": "passed",
        "ranks": [
            {
                "rank": i,
                "host": f"node-{i // 2}",
                "device": i % 2,
                "dispatch": True,
                "round_trip": True,
            }
            for i in range(4)
        ],
        "performance": {
            "rank_us": times,
            "step_ms": [v / 1000 for v in maxima],
            "p50_ms": 0.55,
            "p99_ms": 0.991,
            "max_ms": 1.0,
            "tokens_per_step": 64,
            "tokens_per_second": 640000 / 5.5,
            "dtype": "float32",
            "cross_node_bytes_per_step": 2 * 64 * 128 * 4,
        },
        "soak": {
            "steps": 300,
            "elapsed_ms": 3000,
            "reason": "",
            "ranks": [
                {
                    "rank": i,
                    "elapsed_ms": 3000 + i,
                    "peak_allocated_kib": 256,
                    "reserved_kib": 512,
                    "first_error_step": 0,
                    "max_growth_kib": 0,
                }
                for i in range(4)
            ],
        },
    }
    return {"config": config, "result": result}


def test_multinode_report_replays_probe(tmp_path):
    sample = synthetic_exchange()
    inputs = tmp_path / "input.json"
    inputs.write_text(json.dumps(sample["config"]))
    evidence = tmp_path / "result.json"
    case = {"id": "pair", "skill": "nccl-to-hccl", "config": str(inputs)}

    def replay(result):
        evidence.write_text(json.dumps(result))
        return m.report("synthetic", [case], {"pair": str(evidence)})

    row = sample["result"]
    report = replay(row)
    assert report["status"] == "passed"
    assert report["checks"][0]["soak_ms"] == 3000
    assert "0.550" in report["markdown"]
    assert "0.991" in report["markdown"]
    perf = report["checks"][0]["performance"]
    assert perf["steps"] == 10
    assert perf["p999_ms"] == pytest.approx(0.9991)
    assert perf["max_ms"] == 1.0
    assert perf["slowest_step"] == 7
    assert "P99.9 (ms)" in report["markdown"]
    assert "0.999100 | 1.000 | 7 |" in report["markdown"]

    with pytest.raises(ValueError, match="hostnames"):
        replay(row | {"ranks": [r | {"host": "same"} for r in row["ranks"]]})
    with pytest.raises(ValueError, match="incomplete HCCL"):
        replay(row | {"observed_recv": []})
    with pytest.raises(ValueError, match="incomplete HCCL"):
        replay(row | {"dtype": "float32"})
    perf = row["performance"]
    with pytest.raises(ValueError, match="timing samples"):
        replay(row | {"performance": perf | {"rank_us": perf["rank_us"][:-1]}})
    with pytest.raises(ValueError, match="summary"):
        replay(row | {"performance": perf | {"p99_ms": 0.0}})
    soak = row["soak"]
    with pytest.raises(ValueError, match="soak"):
        replay(row | {"soak": soak | {"steps": 1}})
    for change in [
        {"elapsed_ms": 2999},
        {"first_error_step": 500},
        {"max_growth_kib": 1025},
    ]:
        ranks = [soak["ranks"][0] | change, *soak["ranks"][1:]]
        with pytest.raises(ValueError, match="soak"):
            replay(
                row
                | {
                    "soak": soak
                    | {"ranks": ranks, "elapsed_ms": ranks[0]["elapsed_ms"]}
                }
            )
    failed = replay(row | {"status": "failed", "reason": "soak output mismatch"})
    assert failed["status"] == "failed"
    assert "soak output mismatch" in failed["markdown"]


def test_moe_trace_preserves_local_waits_and_rejects_missing_events():
    from autoresearch.ascend.moe_trace import trace_steps

    # Level1 rank 1, step 187. Only the relevant X events, in export order.
    events = [
        {"ph": "X", "ts": ts, "name": name, "dur": dur}
        for ts, name, dur in [
            ("1797769599208919.800", "c10d::alltoall_base_", 6414.21),
            ("1797769599215454.800", "c10d::alltoall_base_", 260.1),
            ("1797769599215856.800", "end_sync", 221.98),
            ("1797769599208682.350", "moe_step_0", 7405.57),
            ("1797769599215868.395", "hcom_alltoallv__612_563_1", 22.68),
            ("1797769599209313.575", "hcom_alltoallv__612_562_1", 14.98),
            ("1797769599215452.295", "aclnnMatmul_MatMulCommon_MatMulV2", 4.32),
            ("1797769599216000.915", "aclnnAdd_AddAiCore_Add", 5.1),
            ("1797769599207552.855", "hcom_allReduce__612_561_1", 518.34),
        ]
    ]
    tied = [*events]
    tied[0] = events[0] | {"ts": events[3]["ts"]}
    assert trace_steps(tied, 1)[0]["max_host_alltoall_us"] == 6414.21
    (step,) = trace_steps(events, 1)
    assert step["dispatch_us"] == 14.98
    assert step["return_us"] == 22.68
    assert step["between_us"] == pytest.approx(6539.84)
    assert step["host_after_add_us"] == pytest.approx(81.905)
    assert step["max_host_alltoall_us"] == 6414.21
    assert step["barrier_to_step_us"] == pytest.approx(611.155)
    assert step["runtime_after_add_us"] is None
    api = {
        "ph": "X",
        "ts": "1797769599215900.000",
        "name": "AscendCL@aclrtSynchronizeDeviceWithTimeout",
        "dur": 150,
    }
    nested = trace_steps(events + [api, api], 1)[0]
    assert nested["runtime_after_add_us"] == pytest.approx(43.985)
    assert nested["after_sync_us"] == pytest.approx(9.14)
    for bad in [
        events[:-1],
        events[:-2] + events[-1:],
        events + [events[4]],
        events[0:4] + events[5:],
    ]:
        with pytest.raises(ValueError):
            trace_steps(bad, 1)
    with pytest.raises(ValueError):
        trace_steps(events, 2)


def test_graph_evidence_requires_capture_and_memory_per_rank():
    from autoresearch.ascend.moe_forward import validate_measurements

    sample = synthetic_exchange()
    result = sample["result"]
    opts = sample["config"]["moe"] | {"execution": "graph"}
    # A relabelled eager run cannot be accepted as a graph measurement.
    with pytest.raises(ValueError, match="execution"):
        validate_measurements(result, result | {"moe": opts}, opts)


def test_profile_is_separate_from_timing(tmp_path, monkeypatch):
    from autoresearch.ascend_moe_profile import run

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    data = json.loads((SKILLS / "nccl-to-hccl/templates/multinode.json").read_text())
    with pytest.raises(ValueError, match="soak_seconds"):
        run("collect", data, tmp_path)
    data["moe"]["soak_seconds"] = 0
    assert run("collect", data, tmp_path)["status"] == "not_run"
    with pytest.raises(FileNotFoundError):
        run("analyze", data, tmp_path)
    rank = tmp_path / "rank0"
    rank.mkdir()
    (rank / "metadata.json").write_text(
        json.dumps({"rank": 0, "input_sha256": "other"})
    )
    with pytest.raises(ValueError, match="metadata"):
        run("analyze", data, tmp_path)


def test_moe_windows_recompute_percentiles_and_validate_resources():
    from autoresearch.ascend.moe_forward import (
        merge_windows,
        summarize_times,
        validate_measurements,
    )

    plan = m.splits([[1, 1], [1, 1]], 1, nodes=2)
    opts = {
        "warmup": 1,
        "steps": 3,
        "soak_seconds": 0,
        "max_growth_bytes": 0,
        "execution": "graph",
        "windows": 2,
    }

    def window(times, capture):
        return {
            **summarize_times(times, 2),
            "execution": "graph",
            "dtype": "float32",
            "cross_node_bytes_per_step": 16,
            "peak_allocated_kib": [1, 2],
            "peak_reserved_kib": [4, 4],
            "capture_us": capture,
        }

    first = window([[1000, 1000, 1000], [2000, 1000, 1000]], [3, 5])
    second = window([[1000, 1000, 10000], [1000, 2000, 1000]], [6, 1])
    perf = merge_windows([first, second])
    assert perf["capture_us"] == [6, 5]
    assert perf["step_ms"] == [2, 1, 1, 1, 2, 10]
    assert perf["p99_ms"] == pytest.approx(9.6)
    row = {"moe": opts, "performance": perf}
    summary = validate_measurements(plan, row, opts)["performance"]
    assert summary["p50_ms"] == 1.5
    assert summary["p999_ms"] == pytest.approx(9.96)
    assert summary["slowest_step"] == 5
    perf["capture_us"][1] = 1
    with pytest.raises(ValueError, match="window"):
        validate_measurements(plan, row, opts)
    with pytest.raises(ValueError, match="timing"):
        validate_measurements(plan, row | {"performance": first}, opts)


def test_moe_windows_do_not_repeat_soak_or_profile(tmp_path, monkeypatch):
    from autoresearch.ascend_moe_profile import run

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    data = json.loads((SKILLS / "nccl-to-hccl/templates/hotspot16.json").read_text())
    data["moe"].update(windows=6, steps=10000)
    assert m.run("nccl-to-hccl", data)["status"] == "not_run"
    with pytest.raises(ValueError, match="window"):
        run("collect", data, tmp_path)
    data["moe"]["soak_seconds"] = 3600
    with pytest.raises(ValueError, match="window"):
        m.run("nccl-to-hccl", data)


def test_rotating_hotspot(monkeypatch):
    from autoresearch.ascend.moe_forward import route_plans

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    cfg = json.loads((SKILLS / "nccl-to-hccl/templates/hotspot16.json").read_text())
    cfg["moe"].update(routing="rotate", sync="stream")
    base, alt = route_plans(m.run("nccl-to-hccl", cfg))
    assert sum(alt["recv"][8]) == sum(base["recv"][0]) == 736
    assert sum(alt["recv"][0]) == 224
    assert alt["cross_node_rows"] == base["cross_node_rows"]
    cfg["moe"]["sync"] = "none"
    with pytest.raises(ValueError):
        m.run("nccl-to-hccl", cfg)


def test_rotate_rejects_no_change_or_different_volume(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    cfg = json.loads((SKILLS / "nccl-to-hccl/templates/hotspot16.json").read_text())
    cfg["moe"].update(routing="rotate", execution="graph_counter", sync="reduce")
    assert m.run("nccl-to-hccl", cfg)["status"] == "not_run"
    for matrix in (
        [[1, 1], [1, 1]],
        [[2, 2, 0, 0], [2, 2, 0, 0], [0, 0, 2, 2], [1, 1, 1, 1]],
    ):
        with pytest.raises(ValueError, match="rotate"):
            m.run("nccl-to-hccl", cfg | {"send": matrix})


@pytest.mark.parametrize(
    "module", ["ascend_migration", "ascend_moe_profile", "performance"]
)
def test_cli_help_needs_only_standard_library(module):
    result = subprocess.run(
        [sys.executable, "-S", "-m", f"autoresearch.{module}", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "usage:" in result.stdout


def test_interval_union_preserves_validation_and_exposed_time():
    ranks = {"0": {"compute": [[2, 6], [0, 4], [2, 6]], "comm": [[4, 8], [8, 10]]}}
    result = m.run("ascend-profiling", {"unit": "us", "ranks": ranks})
    assert result["ranks"]["0"] == {"compute": 6, "comm": 6, "overlap": 2, "exposed": 4}
    ranks["0"]["comm"] = [[2, 2]]
    with pytest.raises(ValueError, match="nonpositive interval"):
        m.run("ascend-profiling", {"unit": "us", "ranks": ranks})


@pytest.mark.parametrize(
    "skill,change",
    [
        ("kernel-correctness", {"actual": [100, 2]}),
        ("ascend-capability-check", {}),
        ("ascend-environment-check", {}),
        ("nccl-to-hccl", {}),
    ],
)
def test_pinned_success_requires_matching_observations(
    tmp_path, monkeypatch, skill, change
):
    monkeypatch.setitem(sys.modules, "torch", None)

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    data = config(skill) | change
    row = m.run(skill, data)
    if skill == "nccl-to-hccl":
        row["recv"][0][0] += 1
    else:
        assert row["status"] != "passed"
        row.update(status="passed", reason="")
    path = tmp_path / "case.json"
    path.write_text(json.dumps(data))
    out = tmp_path / "result.json"
    out.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        m.report(
            "example",
            [{"id": "case", "skill": skill, "config": str(path)}],
            {"case": str(out)},
        )


@pytest.mark.parametrize(
    "field,value",
    [
        (("ranks", 0, "rank"), False),
        (("ranks", 0, "device"), False),
        (("observed_recv", 0, 0), 8.0),
        (("offsets", 1, 1), 0),
        (("send_elements", 0, 0), 1),
        (("soak", "ranks", 1, "rank"), True),
        (("soak", "ranks", 0, "peak_allocated_kib"), -1),
        (("performance", "rank_us", 0, 0), True),
        (("performance", "p999_ms"), 0),
        (("performance", "capture_us"), [100]),
        (("reason",), "payload mismatch"),
    ],
)
def test_exchange_rejects_inconsistent_raw_evidence(tmp_path, field, value):
    sample = synthetic_exchange()
    row = sample["result"]
    for key in field[:-1]:
        row = row[key]
    row[field[-1]] = value
    path = tmp_path / "input.json"
    path.write_text(json.dumps(sample["config"]))
    out = tmp_path / "out.json"
    out.write_text(json.dumps(sample["result"]))
    with pytest.raises(ValueError):
        m.report(
            "synthetic",
            [{"id": "pair", "skill": "nccl-to-hccl", "config": str(path)}],
            {"pair": str(out)},
        )


def test_replay_pinned_templates_does_not_probe_devices(tmp_path, monkeypatch):
    from autoresearch.ascend import hccl_exchange

    monkeypatch.setattr(
        hccl_exchange,
        "verify_exchange",
        lambda *_: pytest.fail("unexpected collective"),
    )
    for name in [*m.REPLAYABLE, "nccl-to-hccl"]:
        data = config(name)
        path = tmp_path / "input.json"
        path.write_text(json.dumps(data))
        out = tmp_path / "out.json"
        row = m.run(name, data)
        out.write_text(json.dumps(row))
        case = {"id": "case", "skill": name, "config": str(path)}
        report = m.report("example", [case], {"case": str(out)})
        assert report["checks"][0]["verification"] == "recomputed"


def level1_step(step, rank):
    # Local clocks differ by 10 s. The rank with longer dispatch has a shorter prelude.
    origin = rank * 10_000_000 + 1000 * step
    events = [
        (0, 5, "hcom_allReduce_0"),
        (10 + rank * 20, 130 - rank * 20, "moe_step_" + str(step)),
        (35, 3, "c10d::alltoall_base_"),
        (73, 3, "c10d::alltoall_base_"),
        (40 + rank * 20, 24 - rank * 20, "hcom_alltoallv_1"),
        (66, 3, "aclnnMatmul_MatMul"),
        (80, 10, "hcom_alltoallv_2"),
        (95, 5, "aclnnAdd_Add"),
        (105, 30, "end_sync"),
        (101, 10, "AscendCL@aclrtSynchronizeStream"),
        (108, 8, "AscendCL@aclrtSynchronizeStreamWithTimeout"),
        (130, 15, "AscendCL@aclrtSynchronizeDevice"),
    ]
    return [
        {"name": name, "ts": str(origin + start), "dur": duration, "ph": "X"}
        for start, duration, name in events
    ]


def test_moe_runtime_union_clips_api_to_marker_and_after_add():
    from autoresearch.ascend.moe_events import trace_steps

    (row,) = trace_steps(level1_step(0, 0), 1)
    assert row["runtime_after_add_us"] == 16
    assert row["sync_outside_runtime_us"] == 14
    assert (
        row["before_sync_us"]
        + row["sync_outside_runtime_us"]
        + row["runtime_after_add_us"]
        + row["after_sync_us"]
        == row["host_after_add_us"]
    )


@pytest.mark.parametrize(
    "bad", ["ts", "marker", "extra_add", "sync", "missing", "malformed"]
)
def test_moe_corrupt_level1_evidence_rejected(bad):
    from autoresearch.ascend.moe_events import trace_steps

    events = level1_step(0, 0)
    if bad == "ts":
        events[0]["ts"] = "bogus"
    elif bad == "marker":
        events[8]["name"] = "end_sync_other"
    elif bad == "extra_add":
        events.append(events[7])
    elif bad == "sync":
        events[8].update(ts="10", dur=1)
    elif bad == "missing":
        del events[6]["dur"]
    else:
        events.append(1)
    with pytest.raises(ValueError):
        trace_steps(events, 1)


def moe_profile_files(root):
    from workflow_samples import moe_windows

    from autoresearch.ascend.inputs import input_digest

    config = moe_windows()["arms"][0]["raw_metrics"]["windows"][0]["log"]["config"]
    for rank in range(2):
        folder = root / f"rank{rank}"
        trace = folder / "worker" / "ASCEND_PROFILER_OUTPUT" / "trace_view.json"
        trace.parent.mkdir(parents=True)
        (folder / "metadata.json").write_text(
            json.dumps({"rank": rank, "input_sha256": input_digest(config)})
        )
        trace.write_text(
            json.dumps([ev for step in range(3) for ev in level1_step(step, rank)])
        )
    return config


def test_moe_analysis_pairs_local_phase_peaks_and_exposes_missing_runtime(tmp_path):
    from autoresearch.ascend_moe_profile import run
    from autoresearch.performance.findings import validate_findings

    config = moe_profile_files(tmp_path)
    path = next((tmp_path / "rank0").rglob("trace_view.json"))
    events = json.loads(path.read_text())
    path.write_text(
        json.dumps([e for e in events if not e["name"].startswith("AscendCL")])
    )
    result = run("analyze", config, tmp_path)
    assert len(result["ranks"][1]["steps"]) == 3
    diagnostic = result["diagnosis"]
    first = diagnostic["steps"][0]
    assert first["wall_us"] == 130 and first["slowest_ranks"] == [0]
    assert first["rank_spread_us"] == 20
    peaks = diagnostic["phases"]
    assert peaks["dispatch_us"]["peak_ranks"] == [0]
    assert peaks["dispatch_us"]["p99_us"] == 24
    assert peaks["pre_dispatch_us"]["peak_ranks"] == [1]
    assert peaks["host_after_add_us"]["peak_ranks"] == [0, 1]
    assert peaks["runtime_after_add_us"]["p99_us"] is None
    assert peaks["runtime_after_add_us"]["complete_steps"] == 0
    findings = validate_findings(diagnostic["findings"])["findings"]
    assert findings and all(row["critical_path"] is False for row in findings)
    assert any(
        row["phase"] == "dispatch" and "rank 1" in row["hypothesis"] for row in findings
    )


def test_ascend_profile_round_trip_without_optional_packages(tmp_path):
    from workflow_samples import moe_windows

    data = moe_profile_files(tmp_path)
    cfg = tmp_path / "case.json"
    cfg.write_text(json.dumps(data))

    def invoke(module, *args):
        return subprocess.run(
            [sys.executable, "-S", "-m", "autoresearch." + module, *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

    result = invoke("ascend_moe_profile", "manifest", cfg, tmp_path)
    assert result.returncode == 0, result.stderr
    manifest = tmp_path / "manifest.json"
    manifest.write_text(result.stdout)
    process = invoke("profile_analyzer", "diagnose", manifest)
    assert process.returncode == 0, process.stderr
    diagnosis = json.loads(process.stdout)
    assert len(diagnosis["traces"]) == 2 and diagnosis["scope"] == "profiled_steps_only"
    assert diagnosis["steps"][0]["ranks"][1]["recv_rows"] == 2
    assert diagnosis["capture_id"] is None
    assert diagnosis["findings"] == json.loads(
        invoke("profile_analyzer", "diagnose", manifest, "--findings-only").stdout
    )
    record = moe_windows()
    arm = record["arms"][0]
    link = {key: arm[key] for key in ("code_revision", "environment", "config_hash")}
    link.update(
        version=1,
        task_id=record["task_id"],
        arm_id="baseline",
        workload=record["workload"],
        boundary="moe_forward",
        manifest="manifest.json",
        manifest_sha256=diagnosis["manifest_sha256"],
    )
    binding = tmp_path / "binding.json"
    binding.write_text(json.dumps(link))
    benchmark = tmp_path / "benchmark.json"
    for limit, expected in [(3, "accepted"), (1, "rejected")]:
        record["measurement"]["evidence"]["max_p999_ms"] = limit
        benchmark.write_text(json.dumps(record))
        plain = invoke("workflow.benchmark", benchmark)
        attached = invoke("workflow.benchmark", benchmark, "--profile", binding)
        assert attached.returncode == 0, attached.stderr
        report = json.loads(attached.stdout)
        assert report.pop("profiles") == {"baseline": diagnosis}
        assert report == json.loads(plain.stdout) and report["decision"] == expected
    link.update(arm_id="candidate", config_hash=record["arms"][1]["config_hash"])
    binding.write_text(json.dumps(link))
    wrong = invoke("workflow.benchmark", benchmark, "--profile", binding)
    assert wrong.returncode and "MoE" in wrong.stderr and not wrong.stdout
    raw = next((tmp_path / "rank1").rglob("trace_view.json"))
    raw.write_text(raw.read_text() + " ")
    stale = invoke("profile_analyzer", "diagnose", manifest)
    assert stale.returncode == 1 and not stale.stdout and "SHA-256" in stale.stderr


@pytest.mark.parametrize(
    "bad",
    [
        "rank",
        "extra",
        "metadata",
        "trace",
        "duplicate",
        "reformatted",
        "unit",
        "steps",
        "unknown",
        "capture",
        "omitted",
        "format",
    ],
)
def test_ascend_manifest_reopens_unique_originals(tmp_path, bad, monkeypatch):
    from autoresearch.ascend_moe_profile import run
    from autoresearch.profile_analyzer import trace_io
    from autoresearch.profile_analyzer.diagnosis import diagnose

    config = moe_profile_files(tmp_path)
    monkeypatch.setattr(trace_io, "STREAM_CHUNK", 13)
    manifest = run("manifest", config, tmp_path)
    meta = tmp_path / "rank0" / "metadata.json"
    raw = next((tmp_path / "rank1").rglob("trace_view.json"))
    if bad == "rank":
        meta.write_text(json.dumps(json.loads(meta.read_text()) | {"rank": False}))
    elif bad == "extra":
        (tmp_path / "rank2").mkdir()
    elif bad == "metadata":
        meta.write_text(meta.read_text() + " ")
    elif bad == "trace":
        raw.write_text(raw.read_text() + " trailing")
    elif bad in ("duplicate", "reformatted"):
        original = next((tmp_path / "rank0").rglob("trace_view.json"))
        if bad == "duplicate":
            raw.write_bytes(original.read_bytes())
        else:
            raw.write_text(json.dumps(json.loads(original.read_text()), sort_keys=True))
        with pytest.raises(ValueError, match="duplicate raw trace"):
            run("manifest", config, tmp_path)
    elif bad == "capture":
        meta.write_text(
            json.dumps(json.loads(meta.read_text()) | {"capture_id": "a" * 32})
        )
    elif bad == "steps":
        manifest["config"]["moe"]["steps"] = 4
    elif bad == "unit":
        manifest["time_unit"] = "ns"
    elif bad == "unknown":
        manifest["findings"] = []
    elif bad == "omitted":
        manifest["traces"].pop()
    else:
        manifest["format"] = "other"
    with pytest.raises(ValueError):
        diagnose(manifest, tmp_path)


def test_moe_rotate_graph_uses_post_warmup_route_and_one_capture(tmp_path):
    from autoresearch.ascend.inputs import input_digest
    from autoresearch.ascend_moe_profile import run
    from autoresearch.profile_analyzer.diagnosis import diagnose

    data = json.loads((SKILLS / "nccl-to-hccl/templates/hotspot16.json").read_text())
    data["moe"].update(
        steps=3, execution="graph_counter", routing="rotate", sync="reduce"
    )
    for rank in range(16):
        root = tmp_path / f"rank{rank}"
        trace = root / "worker" / "ASCEND_PROFILER_OUTPUT" / "trace_view.json"
        trace.parent.mkdir(parents=True)
        meta = {
            "rank": rank,
            "input_sha256": input_digest(data),
            "capture_id": "a" * 32,
        }
        (root / "metadata.json").write_text(json.dumps(meta))
        rows = []
        for step in range(3):
            for event in level1_step(step, rank % 2):
                if event["name"].startswith("c10d"):
                    continue
                event["ts"] = str(int(event["ts"]) + rank * 10000)
                rows.append(event)
        trace.write_text(json.dumps(rows))
    manifest = run("manifest", data, tmp_path)
    report = diagnose(manifest, tmp_path)
    assert report["capture_id"] == "a" * 32
    assert [s["route_index"] for s in report["steps"]] == [1, 0, 1]
    assert [s["ranks"][8]["recv_rows"] for s in report["steps"]] == [736, 224, 736]
    assert report["phases"]["max_host_alltoall_us"]["max_us"] is None
    assert len(report["steps"][0]["slowest_ranks"]) == 8
    (root / "metadata.json").write_text(json.dumps(meta | {"capture_id": "b" * 32}))
    with pytest.raises(ValueError, match="metadata"):
        run("manifest", data, tmp_path)


def test_formal_rotate_resets_after_each_odd_length_window():
    from autoresearch.ascend.moe_evidence import (
        merge_windows,
        summarize_times,
        validate_measurements,
    )

    plan = m.splits([[2, 0, 1, 1], [1, 1, 1, 1]] * 2, 1, nodes=2)
    opts = {
        "routing": "rotate",
        "execution": "graph",
        "warmup": 1,
        "steps": 3,
        "windows": 2,
        "soak_seconds": 0,
        "max_growth_bytes": 0,
    }
    windows = []
    for timings in [[1, 5, 3], [6, 2, 4]]:
        windows.append(
            {
                **summarize_times([[v * 1000 for v in timings]] * 4, 8),
                "execution": "graph",
                "dtype": "float32",
                "cross_node_bytes_per_step": 64,
                "capture_us": [1] * 4,
                "peak_allocated_kib": [1] * 4,
                "peak_reserved_kib": [2] * 4,
            }
        )
    raw = {"moe": opts, "performance": merge_windows(windows)}
    stats = validate_measurements(plan, raw, opts)["performance"]
    assert stats["slowest_step"] == 3 and stats["slowest_route_index"] == 1
    original, shifted = stats["routes"]
    assert [original["steps"], shifted["steps"]] == [2, 4]
    assert original["p99_ms"] == pytest.approx(4.97)
    assert shifted["p99_ms"] == pytest.approx(5.94)
    assert shifted["slowest_step"] == 3 and shifted["slowest_ranks"] == [0, 1, 2, 3]
    assert stats["p99_ms"] == pytest.approx(5.95)


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_pinned_cases_cannot_share_one_receipt(tmp_path, alias):
    skill = "kernel-correctness"
    case = config(skill)
    original = tmp_path / "case.json"
    original.write_text(json.dumps(case))
    evidence = tmp_path / "result.json"
    evidence.write_text(json.dumps(m.run(skill, case)))
    other = tmp_path / "second.json"
    if alias == "same":
        other = evidence
    elif alias == "symlink":
        other.symlink_to(evidence)
    else:
        other.hardlink_to(evidence)
    checks = [
        {"id": key, "skill": skill, "config": str(original)} for key in ("a", "b")
    ]
    with pytest.raises(ValueError, match="reused evidence"):
        m.report(case["revision"], checks, {"a": str(evidence), "b": str(other)})


@pytest.mark.parametrize(
    ("direction", "value", "limit"),
    [("lower", 1.1, 10), ("higher", 0.7, 30), ("lower", 1.07, 7)],
)
def test_migration_regression_includes_decimal_limit(direction, value, limit):
    result = m.regression([1] * 3, [value] * 3, direction, limit)
    assert result["status"] == "passed"
    assert result["regression_pct"] == limit
    assert (
        m.regression([1] * 3, [value] * 3, direction, limit - 0.00001)["status"]
        == "failed"
    )


def test_tuning_optional_spread_gate_is_recomputed_in_migration_report(tmp_path):
    task = "kernel-autotuning"
    case = config(task)
    stable, noisy = case["candidates"]
    stable.update(ms=[1.14, 1.2, 1.26])
    noisy.update(ms=[0.1, 0.1, 5], correct=True)
    assert m.run(task, case)["ranking"][0][1] == noisy["name"]
    case["max_relative_spread"] = 0.1
    result = m.run(task, case)
    assert result["ranking"] == [(1.2, stable["name"])]
    assert result["rejected"] == [noisy["name"]]
    assert result["relative_spread"][stable["name"]] == 0.1
    assert result["relative_spread"][noisy["name"]] == 49
    original, receipt = tmp_path / "input", tmp_path / "result"
    original.write_text(json.dumps(case))
    checks = [{"id": "tune", "skill": task, "config": str(original)}]
    receipt.write_text(json.dumps(result))
    assert (
        m.report(case["revision"], checks, {"tune": str(receipt)})["status"] == "passed"
    )
    result["relative_spread"][noisy["name"]] = 0
    receipt.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="offline replay"):
        m.report(case["revision"], checks, {"tune": str(receipt)})


@pytest.mark.parametrize("limit", [True, -1, float("inf")])
def test_bad_spread_limit_is_rejected_before_callbacks(limit):
    def unexpected(*args):
        pytest.fail("invalid planning must not build a candidate")

    with pytest.raises(ValueError, match="max_relative_spread"):
        m.benchmark_candidates(
            ["x"],
            build=unexpected,
            verify=unexpected,
            synchronize=unexpected,
            memory=None,
            budget=1,
            max_bytes=3,
            max_relative_spread=limit,
        )


@pytest.mark.parametrize("reuse", ["events", "capture", "independent", "legacy"])
def test_moe_profile_binding_requires_independent_captures(tmp_path, reuse):
    from workflow_samples import moe_windows

    from autoresearch.ascend.inputs import input_digest
    from autoresearch.ascend_moe_profile import run
    from autoresearch.common.json_io import json_fingerprint
    from autoresearch.workflow.benchmark import validate
    from autoresearch.workflow.profile_review import review_profiles

    record = moe_windows()
    paths = []
    for index, arm in enumerate(record["arms"]):
        root = tmp_path / arm["id"]
        moe_profile_files(root)
        config = arm["raw_metrics"]["windows"][0]["log"]["config"]
        for rank in range(2):
            folder = root / f"rank{rank}"
            metadata = {"rank": rank, "input_sha256": input_digest(config)}
            if reuse != "legacy":
                metadata["capture_id"] = (
                    "a" if not index or reuse == "capture" else "b"
                ) * 32
            (folder / "metadata.json").write_text(json.dumps(metadata))
            if index:
                raw = next(folder.rglob("trace_view.json"))
                events = json.loads(raw.read_text())
                if reuse != "events":
                    for event in events:
                        event["ts"] = str(int(event["ts"]) + 100)
                raw.write_text(json.dumps(events, indent=2, sort_keys=True))
        manifest = run("manifest", config, root)
        (root / "manifest.json").write_text(json.dumps(manifest))
        binding = {
            key: arm[key] for key in ("code_revision", "environment", "config_hash")
        }
        binding.update(
            version=1,
            task_id=record["task_id"],
            arm_id=arm["id"],
            workload=record["workload"],
            boundary="moe_forward",
            manifest="manifest.json",
            manifest_sha256=json_fingerprint(manifest),
        )
        paths.append(root / "binding.json")
        paths[-1].write_text(json.dumps(binding))

    summary = validate(record)
    if reuse in ("independent", "legacy"):
        reports = review_profiles(record, summary, paths)
        assert set(reports) == {"baseline", "candidate"}
        return
    with pytest.raises(ValueError, match="Reused raw trace|capture_id"):
        review_profiles(record, summary, paths)
