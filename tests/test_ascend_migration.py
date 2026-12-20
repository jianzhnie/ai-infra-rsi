"""Offline migration contracts and CLI regression tests."""

import json
import sys
from pathlib import Path

import pytest

from autoresearch import ascend_migration as m

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".agents/skills"


def config(skill):
    return json.loads((SKILLS / skill / "templates/config.json").read_text())


@pytest.mark.parametrize("skill", sorted(m.TASKS))
def test_templates(skill, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(m.importlib.metadata, "version", lambda name: "test")
    for file in ("SKILL.md", "references/guide.md", "templates/acceptance.md"):
        assert (SKILLS / skill / file).read_text().strip()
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
    monkeypatch.setattr(m.time, "perf_counter_ns", lambda: next(ticks))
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
        raise m.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(m.importlib.metadata, "version", missing)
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
