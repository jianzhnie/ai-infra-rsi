"""Opt-in HCCL validation with uniform torchrun workers per node."""

import hashlib
import json
import os
import socket
from datetime import timedelta

from autoresearch.common.validation import exact_fields, required_mapping, required_text

from .communication import exchange_plan
from .inputs import input_digest

# Keep probe allocations small even if a production traffic matrix is supplied.
MAX_ELEMENTS = 1_048_576


def build_plan(send, hidden, mode="plan", nodes=1, moe=None):
    if mode not in ("plan", "hccl"):
        raise ValueError("invalid exchange mode")
    plan = exchange_plan(send, hidden, nodes)
    plan["mode"] = mode
    if mode == "hccl":
        validate_probe_size(plan)
    if moe is not None:
        from autoresearch.ascend.moe_evidence import validate_workload

        validate_workload(plan, moe)
        plan["moe"] = moe
    return plan


def splits(send, hidden, mode="plan", nodes=1, moe=None):
    plan = build_plan(send, hidden, mode, nodes, moe)
    if mode == "hccl":
        plan.update(verify_exchange(plan))
    return plan


def payload_ids(send, hidden, rank):
    """Assign contiguous IDs in (src, dst, row, channel) order on the CPU."""
    start = 0
    sent, expected = [], []
    for src, row in enumerate(send):
        for dst, rows in enumerate(row):
            stop = start + rows * hidden
            if src == rank:
                sent.extend(range(start, stop))
            if dst == rank:
                expected.extend(range(start, stop))
            start = stop
    return sent, expected


def validate_hosts(hosts, nodes):
    width = len(hosts) // nodes
    if len(set(hosts)) != nodes or any(
        not name or name != hosts[i // width * width] for i, name in enumerate(hosts)
    ):
        raise ValueError("worker hostnames do not match the declared node layout")


def validate_probe_size(plan):
    if (
        len(plan["send"]) < 2
        or not 0 < sum(map(sum, plan["send_elements"])) <= MAX_ELEMENTS
    ):
        raise ValueError(
            f"HCCL probe needs >=2 ranks and 1..{MAX_ELEMENTS} total elements"
        )


def verify_exchange(plan, *, workload=None):
    send, hidden = plan["send"], plan["hidden"]
    size = len(send)
    validate_probe_size(plan)
    if "LOCAL_RANK" not in os.environ:
        return {
            "status": "not_run",
            "reason": "launch with torchrun on every requested node",
        }
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    local_size = size // plan["nodes"]
    if (
        int(os.environ["LOCAL_WORLD_SIZE"]) != local_size
        or int(os.environ["WORLD_SIZE"]) != size
        or local_rank != rank % local_size
        or not 0 <= rank < size
    ):
        raise ValueError("torchrun worker layout does not match nodes and send rows")

    try:
        import torch
        import torch.distributed as dist
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "torch_npu"}:
            raise
        return {"status": "not_run", "reason": str(exc)}
    if torch.npu.device_count() < local_size:
        return {"status": "not_run", "reason": "insufficient visible NPUs"}

    torch.npu.set_device(local_rank)
    device = f"npu:{local_rank}"

    def tensor(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    def gather(values):
        local = tensor(values)
        buffers = [torch.empty_like(local) for _ in range(size)]
        dist.all_gather(buffers, local)
        return [buf.cpu().tolist() for buf in buffers]

    dist.init_process_group("hccl", timeout=timedelta(seconds=90))
    try:
        # Agree on the full plan before posting variable-sized transfers.
        digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).digest()
        if any(bytes(row) != digest for row in gather(list(digest))):
            raise ValueError("HCCL workers received different plans")
        host = socket.gethostname().encode()
        hosts = [
            bytes(row).rstrip(b"\0").decode()
            for row in gather(list(host.ljust(256, b"\0")))
        ]
        validate_hosts(hosts, plan["nodes"])

        counts = tensor(send[rank])
        received = torch.full_like(counts, -1)
        dist.all_to_all_single(received, counts)
        observed = gather(received.cpu().tolist())
        result = {"observed_recv": observed, "dtype": "int32", "world_size": size}
        if observed != plan["recv"]:
            return {**result, "status": "failed", "reason": "count exchange mismatch"}

        sent, expected = payload_ids(send, hidden, rank)
        src = tensor(sent)
        dst = torch.full((len(expected),), -1, dtype=torch.int32, device=device)
        back = torch.full_like(src, -1)
        inputs, outputs = plan["send_elements"][rank], plan["recv_elements"][rank]
        dist.all_to_all_single(dst, src, outputs, inputs)
        forward_ok = dst.cpu().tolist() == expected
        dist.all_to_all_single(back, dst, inputs, outputs)
        reverse_ok = back.cpu().tolist() == sent
        checks = gather([int(forward_ok), int(reverse_ok)])
        result["ranks"] = [
            {
                "rank": i,
                "host": hosts[i],
                "device": i % local_size,
                "dispatch": bool(fwd),
                "round_trip": bool(rev),
            }
            for i, (fwd, rev) in enumerate(checks)
        ]
        if not all(fwd and rev for fwd, rev in checks):
            return {**result, "status": "failed", "reason": "payload mismatch"}
        if "moe" in plan:
            if workload is None:
                from autoresearch.ascend.moe_forward import benchmark

                workload = benchmark
            metrics = workload(plan, rank, device, gather)
            return {**result, **metrics}
        return {**result, "status": "passed"}
    finally:
        dist.destroy_process_group()


def validate_evidence(plan, result, options):
    """Check pinned results offline, including global rank order."""
    size = len(plan["send"])
    validate_probe_size(plan)
    width = size // plan["nodes"]
    ranks = result.get("ranks", [])
    expected = {
        **plan,
        "mode": "hccl",
        "world_size": size,
        "observed_recv": plan["recv"],
    }
    # Python equality aliases False, 0 and 0.0. Preserve wire types for counts and offsets.
    if (
        input_digest({key: result.get(key) for key in expected})
        != input_digest(expected)
        or result.get("dtype") != "int32"
        or result.get("reason", "") != ""
        or not isinstance(ranks, list)
        or len(ranks) != size
        or any(
            not isinstance(r, dict)
            or type(r.get("rank")) is not int
            or r["rank"] != i
            or type(r.get("device")) is not int
            or r["device"] != i % width
            or r.get("dispatch") is not True
            or r.get("round_trip") is not True
            for i, r in enumerate(ranks)
        )
    ):
        raise ValueError("incomplete HCCL exchange evidence")
    validate_hosts([required_text(r.get("host"), "host") for r in ranks], plan["nodes"])
    if options is not None:
        from autoresearch.ascend.moe_evidence import validate_measurements

        return validate_measurements(plan, result, options)
    if {"moe", "performance", "soak"} & result.keys():
        raise ValueError("Unexpected MoE evidence")
    return {}


def replay_hccl(config, result):
    """Rebuild a pinned live plan offline, without entering verify_exchange."""
    required_mapping(config, "HCCL configuration")
    required_mapping(result, "HCCL result")
    revision = required_text(config.get("revision"), "revision")
    if (
        config.get("mode") != "hccl"
        or result.get("skill") != "nccl-to-hccl"
        or result.get("revision") != revision
        or result.get("status") != "passed"
        or result.get("input_sha256") != input_digest(config)
    ):
        raise ValueError("Expected matching passed HCCL evidence")
    fields = {"revision", "mode", "send", "hidden"} | ({"nodes", "moe"} & config.keys())
    exact_fields(config, fields, "HCCL configuration")
    plan = build_plan(**{k: v for k, v in config.items() if k != "revision"})
    summary = validate_evidence(plan, result, plan.get("moe"))
    fields = set(plan) | {
        "skill",
        "revision",
        "input_sha256",
        "status",
        "dtype",
        "world_size",
        "observed_recv",
        "ranks",
    }
    if "performance" in summary:
        fields.add("performance")
    if "soak_ms" in summary:
        fields.add("soak")
    exact_fields(result, fields, "passed HCCL result")
    return summary
