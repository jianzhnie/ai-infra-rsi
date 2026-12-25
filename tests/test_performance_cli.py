"""Public offline analysis CLIs work outside package-import test setup."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("subcommand", "payload", "arguments"),
    [
        (
            "mfu",
            {
                "effective_tokens": 100,
                "wall_seconds": 2,
                "theoretical_model_flops": 600,
                "actual_executed_flops": None,
                "device_peak_flops_per_second": [300],
                "peak_source": "synthetic",
            },
            [],
        ),
        (
            "moe-load",
            [
                {"expert": 0, "rank": 0, "node": "n0", "tokens": 10},
                {"expert": 1, "rank": 1, "node": "n0", "tokens": 20},
            ],
            [],
        ),
        (
            "serving",
            [
                {
                    "request_id": "a",
                    "status": "success",
                    "ttft_ms": 10,
                    "latency_ms": 20,
                    "output_tokens": 2,
                }
            ],
            ["--window-seconds", "2"],
        ),
        (
            "rl-iteration",
            [
                {
                    "iteration_id": "i0",
                    "policy_version": 1,
                    "start_ms": 0,
                    "end_ms": 50,
                    "generated_samples": 1,
                    "accepted_samples": 1,
                    "stale_samples": 0,
                    "phases": {
                        "rollout": {"start_ms": 0, "end_ms": 10},
                        "reward": {"start_ms": 10, "end_ms": 20},
                        "logprob": {"start_ms": 20, "end_ms": 30},
                        "update": {"start_ms": 30, "end_ms": 40},
                        "weight_sync": {"start_ms": 40, "end_ms": 50},
                    },
                }
            ],
            [],
        ),
    ],
)
def test_offline_cli_executes_from_repository_root(
    tmp_path: Path, subcommand: str, payload, arguments: list[str]
) -> None:
    record = tmp_path / "records.json"
    record.write_text(json.dumps(payload))
    command = [
        sys.executable,
        "-m",
        "autoresearch.performance",
        subcommand,
        str(record),
        *arguments,
    ]
    if subcommand == "serving":
        slo = tmp_path / "slo.json"
        slo.write_text(
            json.dumps({"max_ttft_ms": 50, "max_tpot_ms": 20, "max_latency_ms": 100})
        )
        command.extend(["--slo", str(slo)])

    result = subprocess.run(
        command, cwd=ROOT, check=True, capture_output=True, text=True
    )

    assert isinstance(json.loads(result.stdout), dict)


def test_compare_gemm_raw_cases_without_gpu_dependencies(tmp_path):
    from workflow_samples import gemm_run

    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(gemm_run()))
    command = [sys.executable, "-S", "-m", "autoresearch.performance", "gemm", a]
    report = json.loads(subprocess.check_output(command, cwd=ROOT))
    assert len(report["raw_sha256"]) == 64
    raw = gemm_run()
    timing = raw["cases"][0]["variants"][0]["ranks"][0]["elapsed_ms"]
    timing[:] = [0.6, 1.2, 4.8]
    b.write_text(json.dumps(raw))
    command.extend(["--candidate", b])
    result = json.loads(subprocess.check_output(command, cwd=ROOT))
    (row,) = result["comparisons"]
    assert row["median_speedup"] == 2 and row["p99_speedup"] < 1
    assert "decision" not in result
    for invalid in [
        a.read_text(),
        b.read_text().replace('"seed": 0', '"seed": 1'),
        b.read_text().replace('"rounds": 3', '"rounds": 3, "rounds": 3'),
    ]:
        b.write_text(invalid)
        proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        assert (
            proc.returncode == 1 and not proc.stdout and "Traceback" not in proc.stderr
        )
