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


def moe_windows():
    """Synthetic timings with the same envelope as an HCCL launch."""
    from autoresearch.ascend.hccl_exchange import build_plan
    from autoresearch.ascend.inputs import input_digest
    from autoresearch.ascend.moe_evidence import summarize_times

    spec = training_windows()
    policy = {
        "format": "ascend-moe-forward-v1",
        "nodes": 2,
        "send": [[1, 1], [1, 1]],
        "hidden": 4,
        "routing": "fixed",
        "steps": 3,
        "windows": 1,
        "statistic": "p99_ms",
        "max_p999_ms": 3,
    }
    spec["objective"].update(metric="latency", direction="minimize", constraints=[])
    spec["measurement"].update(
        boundary="moe_forward", warmup=1, repeats=3, evidence=policy
    )
    for i, arm in enumerate(spec["arms"]):
        arm["environment"]["device_count"] = 2
        config = {k: policy[k] for k in ("nodes", "send", "hidden")}
        config.update(
            mode="hccl",
            moe={
                "warmup": 1,
                "steps": 3,
                "soak_seconds": 0,
                "max_growth_bytes": 0,
                "sync": ("device", "stream")[i],
                "execution": "eager",
            },
        )
        plan = build_plan(**config)
        config["revision"] = arm["code_revision"]
        arm["config_hash"] = input_digest(config)
        windows = []
        for j in range(3):
            samples = [[1000, 1000 + j, 1000], [2000 - 500 * i, 999, 998]]
            perf = dict(
                **summarize_times(samples, 2),
                execution="eager",
                capture_us=[0, 0],
                peak_allocated_kib=[1, 1],
                peak_reserved_kib=[2, 2],
                dtype="float32",
                cross_node_bytes_per_step=64,
            )
            result = dict(
                **plan,
                skill="nccl-to-hccl",
                revision=config["revision"],
                input_sha256=arm["config_hash"],
                status="passed",
                world_size=2,
                observed_recv=plan["recv"],
                dtype="int32",
                performance=perf,
                ranks=[
                    {
                        "rank": r,
                        "device": 0,
                        "host": f"worker{r}",
                        "dispatch": True,
                        "round_trip": True,
                    }
                    for r in range(2)
                ],
            )
            windows.append(
                {
                    "artifact_id": f"launch-{i}-{j}",
                    "log": {"config": config, "result": result},
                }
            )
        arm["raw_metrics"] = {"unit": "ms", "windows": windows}
    return spec


def gemm_run(method="graph"):
    """Synthetic elapsed rounds before per-call normalization."""
    multi = method == "gemm_rs"
    world = 2 if multi else 1
    timer = {
        "method": method,
        "inner": 2 if method == "graph" else 1,
        "replays": 3 if method == "graph" else 1,
        "slots": 1 if method == "cupti" else 2,
        "warmup": 5,
        "rounds": 3,
    }
    variants = []
    for name in ["standard", "symmetric"] if multi else ["torch_mm"]:
        ranks = []
        for rank in range(world):
            times = [1.2, 2.4, 3.6]
            if multi:
                times = (
                    ([3, 1, 2] if rank == 0 else [1, 4, 2])
                    if name == "standard"
                    else [2, 2, 2]
                )
            checks = [
                {"slot": s, "index": 0, "reference": 2.125, "actual": 2.0}
                for s in range(timer["slots"])
            ]
            ranks.append({"rank": rank, "elapsed_ms": times, "checks": checks})
        variants.append({"name": name, "ranks": ranks})
    case = {
        "case_id": "tail",
        "m": 3,
        "n": 4,
        "k_per_rank": 8,
        "seed": 0,
        "layout": "NT" if multi else "NN",
        "timer": timer,
        "variants": variants,
    }
    env = {
        "device": "synthetic",
        "device_count": world,
        "framework": "synthetic",
        "runtime": "synthetic",
    }
    return {"format": "bf16-gemm-v1", "environment": env, "cases": [case]}


def rl_replay():
    """Construct fixed-policy iterations without running a rollout or a trainer."""
    spec = replay_spec()
    evidence = spec["trials"][1]["evidence"]
    evidence["checks"] = dict.fromkeys(
        [
            "reward_quality",
            "policy_freshness",
            "train_infer_consistency",
            "training_semantics",
            "recovery",
        ],
        "passed",
    )
    bench = evidence["benchmark"]
    bench["task_id"] = "synthetic-rl"
    bench["objective"]["metric"] = "accepted_samples_per_second"
    bench["workload"].update(
        dataset_revision="held-out-prompts",
        semantics_hash="synthetic-rl-v1",
        batch_and_sequence="5 prompts x 4 rollouts",
    )
    bench["measurement"].update(
        boundary="complete_rl_iteration",
        evidence={
            "format": "rl-iteration-v1",
            "policy_version": 7,
            "reward_semantics_hash": "reward-kl-v1",
            "generated_samples": 20,
            "effective_tokens": 512,
            "max_stale_ratio": 0.1,
            "min_acceptance_ratio": 0.75,
        },
    )
    for arm, duration in zip(bench["arms"], (1000, 900), strict=True):
        windows = []
        for i in range(3):
            stop = duration + (i - 1) * 10
            name = f"{arm['id']}-{i + 1}"
            phases = [
                ("rollout", 0, 400),
                ("reward", 360, 470),
                ("logprob", 470, 550),
                ("update", 550, stop - 60),
                ("weight_sync", stop - 60, stop),
            ]
            iteration = {
                "iteration_id": name,
                "policy_version": 7,
                "start_ms": 0,
                "end_ms": stop,
                "generated_samples": 20,
                "accepted_samples": 16,
                "stale_samples": 2,
                "phases": {
                    key: {"start_ms": start, "end_ms": end}
                    for key, start, end in phases
                },
            }
            log = {
                "device_count": 1,
                "reward_semantics_hash": "reward-kl-v1",
                "effective_tokens": 512,
                "peak_memory_bytes": 910,
                "iteration": iteration,
            }
            windows.append({"artifact_id": f"rl/{name}", "log": log})
        arm["raw_metrics"] = {"unit": "samples/s", "windows": windows}
    return spec
