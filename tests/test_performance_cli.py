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
        str(ROOT / "scripts/analyze_performance.py"),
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
