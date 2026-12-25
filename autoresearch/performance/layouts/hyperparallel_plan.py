"""Offline planning for HyperParallel Trainer's dense, FSDP and expert meshes."""

import hashlib
import json
from collections import Counter

from autoresearch.common.validation import (
    exact_fields,
    nonnegative_integer,
    require_list_size,
)

from .memory import estimate_memory, validate_memory
from .search import AXES, search_layouts
from .topology import cross_node_counts, rank_groups, validate_topology

REVISION = "1cf468691e80dee6249afee2f3851b59c071d8ac"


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
    validate_topology(spec["topology"], search)
    validate_memory(spec["memory"], search["num_experts"])


def _constraint(row, model, search):
    tp, cp, pp = row["tp"], row["cp"], row["pp"]
    if row["etp"] != 1:
        return "unsupported_etp"
    # The pinned resolver checks EDP even for dense models, for which
    # arithmetic search intentionally has no expert pool.
    edp = search["world_size"] // pp // row["ep"]
    if edp % model["edp_shard_size"]:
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
            memory = estimate_memory(row, model, spec["memory"])
            if memory["headroom"] < 0:
                reason = "memory_budget"
        if not reason:
            groups = rank_groups(row, model["edp_shard_size"])
            crossings = cross_node_counts(groups, nodes)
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
        groups = rank_groups(row, model["edp_shard_size"])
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
