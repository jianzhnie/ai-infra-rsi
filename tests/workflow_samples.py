"""Fresh copies of the published workflow examples for each offline test."""

from pathlib import Path

from autoresearch.common.json_io import read_json


def replay_spec():
    return read_json(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/run-bounded-optimization-loop/templates/replay.json"
    )


def kernel_replay():
    spec = replay_spec()
    ev = spec["trials"][1]["evidence"]
    record = ev["benchmark"]
    record["objective"].update(metric="latency", direction="minimize")
    ev["checks"].update(
        numerics="passed", dispatch="passed", representative_shapes="passed"
    )
    for arm, samples in zip(
        record["arms"], [[99, 100, 101], [89, 90, 91]], strict=True
    ):
        arm["raw_metrics"].update(unit="ms", samples=samples)
    return spec


def kernel_case_replay():
    return read_json(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/optimize-kernel-end-to-end/templates/caller-replay.json"
    )


def training_windows():
    return read_json(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/compare-performance-runs/templates/benchmark-windows.json"
    )


def serving_windows():
    spec = replay_spec()
    ev = spec["trials"][1]["evidence"]
    ev["checks"] = dict.fromkeys(["quality", "tail_latency", "failure_rate"], "passed")
    bench = ev["benchmark"]
    bench["objective"].update(metric="goodput", constraints=[])
    fmt = "vllm-ascend-request-v1"
    bench["measurement"].update(
        boundary="request_window",
        evidence={
            "format": fmt,
            "replay_id": "fixed",
            "request_ids": ["x", "y"],
            "slo": {"max_ttft_ms": 50, "max_latency_ms": 300, "max_tpot_ms": None},
            "min_attainment": 0.5,
            "max_failure_ratio": 0,
            "max_p99_ms": 250,
        },
    )
    for arm, seconds in zip(bench["arms"], [1, 0.8], strict=True):
        windows = []
        for i in range(3):
            row = {
                "request_id": "x",
                "status": "success",
                "ttft_seconds": 0.04,
                "latency_seconds": 0.2,
                "output_tokens": 2,
            }
            records = [row | {"request_id": "y"}, row]
            windows.append(
                {
                    "artifact_id": f"{arm['id']}-{i}",
                    "replay_id": "fixed",
                    "log": {
                        "format": fmt,
                        "records": records,
                        "window_seconds": seconds,
                    },
                }
            )
        arm["raw_metrics"] = {"unit": "requests/s", "windows": windows}
    return spec


def raw_caller(serving=False):
    spec = kernel_case_replay()
    ev = spec["trials"][1]["evidence"]
    bench = ev["benchmark"]
    if serving:
        service = serving_windows()["trials"][1]["evidence"]
        ev["checks"] = (
            dict.fromkeys(("dispatch", "numerics", "representative_shapes"), "passed")
            | service["checks"]
        )
        bench["arms"] = service["benchmark"]["arms"]
        bench["measurement"] = service["benchmark"]["measurement"]
        ev["kernel"]["boundary"] = bench["measurement"]["boundary"] = (
            "end_to_end_request"
        )
        bench["objective"]["constraints"] = []
        for window in bench["arms"][1]["raw_metrics"]["windows"]:
            for row in window["log"]["records"]:
                row["latency_seconds"] = 0.16
    else:
        example = training_windows()
        bench["arms"] = example["arms"]
        bench["measurement"] = example["measurement"]
    for arm in bench["arms"]:
        arm["raw_metrics"]["unit"] = "ms"
    for case in ev["kernel"]["cases"]:
        for field in (
            "baseline_samples",
            "candidate_samples",
            "max_abs_error",
            "actual_implementation",
        ):
            del case[field]
        case["observations"] = [
            {
                "actual_implementation": "fused",
                "baseline_ms": 100,
                "candidate_ms": 90,
                "reference": [0, 1],
                "baseline_output": [0, 1],
                "candidate_output": [0.005, 1],
            }
            for _ in range(3)
        ]
    return spec
