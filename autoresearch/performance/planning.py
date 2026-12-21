"""Offline planning for HyperParallel Trainer's dense, FSDP and expert meshes."""

import hashlib
import json
from collections import Counter

from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    nonnegative_integer,
    require_list_size,
    required_text,
)

from .parallel import AXES, search_layouts

REVISION = "1cf468691e80dee6249afee2f3851b59c071d8ac"
GROUPS = (
    "pp",
    "dp",
    "cp",
    "tp",
    "fsdp_replicate",
    "fsdp_shard",
    "edp_replicate",
    "edp_shard",
    "ep",
)


def _expand(search):
    if not isinstance(search, dict) or search.get("expert_mesh") != "stage":
        raise ValueError("HyperParallel requires the stage expert mesh")
    axes = exact_fields(search.get("axes"), set(AXES), "axes").copy()
    for name in ("world_size", "global_batch_size"):
        size = nonnegative_integer(search.get(name), name, positive=True)
        if size > (4096 if name == "world_size" else 1_000_000):
            raise ValueError(f"Planning budget exceeded for {name}")
    for key, values in axes.items():
        if values == "auto":
            total = search["global_batch_size" if key == "mbs" else "world_size"]
            axes[key] = (
                [i for i in range(1, total + 1) if total % i == 0]
                if key != "etp"
                else [1]
            )
    return {**search, "axes": axes}


def _validate(spec, search):
    if spec["revision"] != REVISION:
        raise ValueError("Unsupported HyperParallel revision")
    limit = nonnegative_integer(spec["limit"], "limit", positive=True)
    if limit * search["world_size"] > 32768:
        raise ValueError("Reduce plan limit to bound exported rank memberships")
    model = exact_fields(
        spec["model"],
        {
            "layers",
            "kv_heads",
            "sequence_parallel",
            "sequence_lengths",
            "edp_shard_size",
        },
        "model",
    )
    for key in ("layers", "kv_heads", "edp_shard_size"):
        nonnegative_integer(model[key], key, positive=True)
    if (
        type(model["sequence_parallel"]) is not bool
        or search["attention_heads"] % model["kv_heads"]
    ):
        raise ValueError(
            "Expected boolean sequence_parallel and evenly grouped KV heads"
        )
    lengths = model["sequence_lengths"]
    require_list_size(lengths, "sequence_lengths", 1)
    for length in lengths:
        if (
            nonnegative_integer(length, "sequence length", positive=True)
            > search["sequence_length"]
        ):
            raise ValueError("Input exceeds sequence_length")
    topology = exact_fields(
        spec["topology"], {"rank_nodes", "require_local"}, "topology"
    )
    nodes = topology["rank_nodes"]
    require_list_size(nodes, "rank_nodes", search["world_size"])
    counts = Counter(required_text(node, "node") for node in nodes)
    if len(nodes) != search["world_size"] or set(counts.values()) != {
        search["ranks_per_node"]
    }:
        raise ValueError("rank_nodes must cover uniform nodes exactly")
    if not isinstance(topology["require_local"], list):
        raise ValueError("require_local must be a list")
    if any(key not in GROUPS for key in topology["require_local"]):
        raise ValueError("Unknown local group")
    memory = exact_fields(
        spec["memory"],
        {
            "dense_params",
            "expert_params",
            "state_bytes_per_param",
            "activation_bytes_per_token_layer",
            "workspace_gib",
            "reserve_gib",
            "capacity_gib",
        },
        "memory",
    )
    for key, value in memory.items():
        if key.endswith("_params"):
            nonnegative_integer(value, key, positive=key == "dense_params")
        else:
            finite_number(
                value, key, allow_zero=key in ("workspace_gib", "reserve_gib")
            )
    if bool(memory["expert_params"]) != bool(search["num_experts"]):
        raise ValueError("expert_params must match dense or expert model")


def _constraint(row, model, search):
    tp, cp, pp = row["tp"], row["cp"], row["pp"]
    if row["etp"] != 1:
        return "unsupported_etp"
    if row["groups_in_expert_pool"] % model["edp_shard_size"]:
        return "edp_shard_mismatch"
    if model["layers"] % pp:
        return "uneven_pipeline_layers"
    if model["kv_heads"] % tp:
        return "uneven_kv_heads"
    if model["sequence_parallel"] and tp == 1:
        return "sequence_parallel_requires_tp"
    multiple = cp * search["cp_alignment"] * (tp if model["sequence_parallel"] else 1)
    if any(length % multiple for length in model["sequence_lengths"]):
        return "variable_length_alignment"
    return None


def _groups(row, edp_shard):
    # Row-major global ranks. Each stage is independently reshaped for FSDP and EP.
    pp, tp, cp = row["pp"], row["tp"], row["cp"]
    world = pp * tp * cp * row["dp"]
    edp = row["groups_in_expert_pool"]
    result = {}

    def mesh(**sizes):
        stride = world
        for name, size in sizes.items():
            stride //= size
            result[name] = [
                list(range(base + i, base + i + size * stride, stride))
                for base in range(0, world, size * stride)
                for i in range(stride)
            ]

    mesh(pp=pp, dp=row["dp"], cp=cp, tp=tp)
    mesh(
        pp=pp,
        fsdp_replicate=row["dp_replicate"],
        fsdp_shard=row["dp_shard"] * cp,
        tp=tp,
    )
    mesh(pp=pp, edp_replicate=edp // edp_shard, edp_shard=edp_shard, ep=row["ep"])
    return result


def _estimate(row, model, memory):
    pp, cp = row["pp"], row["cp"]
    scale = memory["state_bytes_per_param"] / (2**30 * pp)
    # Conservative live microbatches for non-interleaved 1F1B, without SP savings.
    live = min(pp, row["micro_batches_per_update"])
    tokens = max(model["sequence_lengths"]) * row["mbs"] * live / cp
    parts = {
        "dense_state": memory["dense_params"]
        * scale
        / (row["tp"] * row["dp_shard"] * cp),
        "expert_state": memory["expert_params"]
        * scale
        / (row["ep"] * model["edp_shard_size"]),
        "activations": tokens
        * (model["layers"] // pp)
        * memory["activation_bytes_per_token_layer"]
        / 2**30,
        "workspace": memory["workspace_gib"],
        "reserve": memory["reserve_gib"],
    }
    parts["required"] = sum(parts.values())
    parts["headroom"] = memory["capacity_gib"] - parts["required"]
    return parts


def _digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def plan_layouts(spec, evidence=None):
    exact_fields(
        spec,
        {"revision", "search", "model", "topology", "memory", "limit"},
        "parallel plan",
    )
    search = _expand(spec["search"])
    report = search_layouts(search)
    _validate(spec, search)
    rows = report.pop("candidates")
    if len(rows) * search["world_size"] > 2_000_000:
        raise ValueError("Narrow axes to bound mesh enumeration")
    model, topo = spec["model"], spec["topology"]
    nodes = topo["rank_nodes"]
    counts = Counter(report["rejected_by_first_reason"])
    eligible = []
    for row in rows:
        reason = _constraint(row, model, search)
        if not reason:
            memory = _estimate(row, model, spec["memory"])
            if memory["headroom"] < 0:
                reason = "memory_budget"
        if not reason:
            groups = _groups(row, model["edp_shard_size"])
            crossings = {
                axis: sum(len({nodes[r] for r in group}) > 1 for group in partition)
                for axis, partition in groups.items()
            }
            if any(crossings[key] for key in topo["require_local"]):
                reason = "nonlocal_group"
        if reason:
            counts[reason] += 1
            report["rejection_examples"].setdefault(reason, row)
            continue
        eligible.append((row, memory, crossings))
    eligible.sort(
        key=lambda item: (
            sum(item[2].values()),
            item[1]["required"],
            item[0]["ideal_flush_bubble_fraction"],
        )
    )
    plans = []
    input_hash = _digest(spec)
    for row, memory, crossings in eligible[: spec["limit"]]:
        config = {
            "accelerator": {
                **{k + "_size": row[k] for k in ("tp", "pp", "cp", "ep")},
                "sequence_parallel": model["sequence_parallel"],
            },
            "fsdp_config": {
                "dp_shard_size": row["dp_shard"] * row["cp"],
                "edp_shard_size": model["edp_shard_size"],
            },
            "training": {
                "global_batch_size": search["global_batch_size"],
                "micro_batch_size": row["mbs"],
            },
        }
        groups = _groups(row, model["edp_shard_size"])
        plans.append(
            {
                "layout": row,
                "config": config,
                "groups": groups,
                "cross_node_groups": crossings,
                "memory_gib": memory,
                "input_sha256": input_hash,
                "status": "requires_parser_and_groups",
            }
        )
    if evidence is not None:
        exact_fields(
            evidence,
            {"revision", "input_sha256", "parser_accepted", "config", "groups"},
            "evidence",
        )
        if (
            evidence["revision"] != REVISION
            or evidence["input_sha256"] != input_hash
            or evidence["parser_accepted"] is not True
        ):
            raise ValueError("Revision, input or parser acceptance mismatch")
        for plan in plans:
            if _digest(plan["config"]) == _digest(evidence["config"]):
                if _digest(plan["groups"]) != _digest(evidence["groups"]):
                    raise ValueError("Observed rank groups differ")
                plan["status"] = "parser_and_groups_matched"
                break
        else:
            raise ValueError("No matching exported config")
    return {
        **report,
        "revision": REVISION,
        "plans": plans,
        "candidate_count": len(eligible),
        "rejected_by_first_reason": dict(counts),
        "status": "planned" if plans else "no_candidate",
        "unverified": ["peak_memory", "numerics", "throughput"],
    }
