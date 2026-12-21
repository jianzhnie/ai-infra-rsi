"""Bounded arithmetic screening for dense and expert meshes on the same ranks."""

from collections import Counter
from itertools import product
from math import prod

from autoresearch.common.validation import (
    exact_fields,
    nonnegative_integer,
    require_list_size,
)

AXES = ("tp", "pp", "cp", "dp_replicate", "ep", "etp", "mbs")
MAX_COMBINATIONS = 100_000


def _validate(spec: dict) -> None:
    integers = {
        "world_size",
        "ranks_per_node",
        "global_batch_size",
        "sequence_length",
        "cp_alignment",
        "attention_heads",
        "num_experts",
    }
    exact_fields(spec, integers | {"expert_mesh", "axes"}, "Parallel search")
    for key in sorted(integers):
        nonnegative_integer(spec[key], key, positive=key != "num_experts")
    if spec["world_size"] % spec["ranks_per_node"]:
        raise ValueError("world_size must cover whole uniform nodes")
    if spec["expert_mesh"] not in ("stage", "shard_cp_tp", "dp"):
        raise ValueError("Unknown expert_mesh")
    axes = exact_fields(spec["axes"], set(AXES), "axes")
    for key in AXES:
        values = axes[key]
        require_list_size(values, key, 1)
        for value in values:
            nonnegative_integer(value, key, positive=True)
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate value in {key}")
    if prod(map(len, axes.values())) > MAX_COMBINATIONS:
        raise ValueError(
            f"Split the grid into at most {MAX_COMBINATIONS} combinations per input"
        )


def _derive(spec: dict, layout: dict) -> str | None:
    """Return the first blocking constraint, or populate derived dimensions."""
    tp, pp, cp, replicas, ep, etp, mbs = (layout[key] for key in AXES)
    world = spec["world_size"]
    dp, remainder = divmod(world, tp * pp * cp)
    if remainder:
        return "world_not_divisible_by_tp_pp_cp"
    if dp % replicas:
        return "dp_not_divisible_by_replicas"
    if spec["attention_heads"] % tp:
        return "uneven_query_heads"
    if spec["sequence_length"] % (cp * spec["cp_alignment"]):
        return "sequence_alignment"
    micro, remainder = divmod(spec["global_batch_size"], dp * mbs)
    if remainder:
        return "non_integral_micro_batches"
    shard = dp // replicas
    experts = spec["num_experts"]
    if not experts and (ep != 1 or etp != 1):
        return "dense_model"
    if experts % ep:
        return "uneven_expert_placement"
    # The replica axis is outside the shard_cp_tp mesh. Only the stage
    # policy exposes an independent expert tensor-parallel dimension.
    policy = spec["expert_mesh"]
    if policy != "stage" and etp != 1:
        return "independent_etp_unsupported"
    pool = {"stage": world // pp, "shard_cp_tp": shard * cp * tp, "dp": dp}[policy]
    if pool % (ep * etp):
        return "expert_group_does_not_fit"
    layout.update(
        dp=dp,
        dp_shard=shard,
        micro_batches_per_update=micro,
        expert_pool_ranks=pool if experts else None,
        groups_in_expert_pool=pool // (ep * etp) if experts else None,
        ideal_flush_bubble_fraction=(pp - 1) / (micro + pp - 1),
        necessarily_cross_node=[
            key
            for key in ("tp", "cp", "ep", "etp")
            if layout[key] > spec["ranks_per_node"]
        ],
    )
    return None


def search_layouts(spec: dict) -> dict:
    _validate(spec)
    candidates = []
    counts = Counter()
    examples = {}
    for values in product(*(sorted(spec["axes"][key]) for key in AXES)):
        layout = dict(zip(AXES, values, strict=True))
        reason = _derive(spec, layout)
        if reason:
            counts[reason] += 1
            examples.setdefault(reason, layout)
        else:
            candidates.append(layout)
    return {
        "status": "requires_framework_validation" if candidates else "no_candidate",
        "expert_mesh": spec["expert_mesh"],
        "examined": len(candidates) + sum(counts.values()),
        "rejected_by_first_reason": dict(counts),
        "rejection_examples": examples,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "unverified": [
            "framework_constraints",
            "rank_mapping",
            "peak_memory",
            "numerics",
            "throughput",
        ],
    }
