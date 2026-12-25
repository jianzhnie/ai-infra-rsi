"""Map independent unprofiled Ascend MoE launches to forward-only samples."""

import math

from autoresearch.ascend.hccl_exchange import build_plan, replay_hccl
from autoresearch.common.json_io import json_fingerprint
from autoresearch.common.validation import exact_fields, finite_number, required_mapping

FORMAT = "ascend-moe-forward-v1"


def validate_policy(measurement, objective):
    policy = measurement["evidence"]
    fields = {
        "format",
        "send",
        "hidden",
        "nodes",
        "routing",
        "steps",
        "windows",
        "statistic",
    }
    if "max_p999_ms" in policy:
        fields.add("max_p999_ms")
        finite_number(policy["max_p999_ms"], "max_p999_ms")
    exact_fields(policy, fields, "MoE measurement policy")
    if (
        measurement["boundary"] != "moe_forward"
        or objective["metric"] != "latency"
        or objective["direction"] != "minimize"
        or policy["statistic"] not in ("p50_ms", "p99_ms", "p999_ms")
        or any(c["metric"] != "latency" for c in objective.get("constraints", []))
    ):
        raise ValueError("MoE evidence requires forward-only latency in ms")
    # Validate topology, routing and window limits even before samples arrive.
    build_plan(
        policy["send"],
        policy["hidden"],
        mode="hccl",
        nodes=policy["nodes"],
        moe={
            "routing": policy["routing"],
            "warmup": measurement["warmup"],
            "steps": policy["steps"],
            "windows": policy["windows"],
            "soak_seconds": 0,
            "max_growth_bytes": 0,
        },
    )


def launch(log, policy, devices):
    exact_fields(log, {"config", "result"}, "MoE launch")
    config = required_mapping(log["config"], "MoE configuration")
    result = required_mapping(log["result"], "MoE evidence")
    opts = required_mapping(config.get("moe"), "MoE options")
    if (
        config.get("send") != policy["send"]
        or config.get("hidden") != policy["hidden"]
        or config.get("nodes", 1) != policy["nodes"]
        or opts.get("routing", "fixed") != policy["routing"]
        or opts.get("steps") != policy["steps"]
        or opts.get("windows", 1) != policy["windows"]
        or opts.get("soak_seconds") != 0
        or devices != len(policy["send"])
    ):
        raise ValueError("MoE launch differs from planned work or device count")
    summary = replay_hccl(config, result)["performance"]
    perf = result["performance"]
    blocked = []
    if "max_p999_ms" in policy and summary["p999_ms"] > policy["max_p999_ms"]:
        blocked.append("p999_latency")
    return {
        **summary,
        "sample": summary[policy["statistic"]],
        "blocked_by": blocked,
        "wall_seconds": math.fsum(perf["step_ms"]) / 1000,
        "input_sha256": result["input_sha256"],
        "revision": config["revision"],
        "warmup": opts["warmup"],
        "hosts_sha256": json_fingerprint(
            {"hosts": [r["host"] for r in result["ranks"]]}
        ),
        "samples_sha256": json_fingerprint({"rank_us": perf["rank_us"]}),
    }


def check_arms(arms, receipts, warmup):
    hosts = set()
    samples = set()
    for arm in arms:
        for row in receipts[arm["id"]]:
            if (
                row["revision"] != arm["code_revision"]
                or row["input_sha256"] != arm["config_hash"].lower()
                or row["warmup"] != warmup
            ):
                raise ValueError(
                    "MoE launch differs from arm revision, configuration or warmup"
                )
            if row["samples_sha256"] in samples:
                raise ValueError("Reused MoE rank timings")
            samples.add(row["samples_sha256"])
            hosts.add(row["hosts_sha256"])
    if len(hosts) != 1:
        raise ValueError("MoE worker host mapping differs between launches")
