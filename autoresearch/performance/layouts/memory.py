"""HyperParallel persistent state and live microbatch memory in GiB."""

from autoresearch.common.validation import (
    exact_fields,
    finite_number,
    nonnegative_integer,
)


def validate_memory(memory, num_experts):
    memory = exact_fields(
        memory,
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
            finite_number(value, key, allow_zero=True)
        else:
            finite_number(
                value, key, allow_zero=key in ("workspace_gib", "reserve_gib")
            )
    if bool(memory["expert_params"]) != bool(num_experts):
        raise ValueError("expert_params must match dense or expert model")


def estimate_memory(row, model, memory):
    pp, cp = row["pp"], row["cp"]
    scale = memory["state_bytes_per_param"] / (2**30 * pp)
    # Conservative live microbatches for non-interleaved 1F1B, without SP savings.
    live = min(pp, row["micro_batches_per_update"])
    tokens = max(model["sequence_lengths"]) * row["mbs"] * live / cp
    # With EP disabled there is no EDP mesh. Budget the full stage's
    # routed parameters until an alternative sharding policy is verified.
    expert_shards = row["ep"] * model["edp_shard_size"] if row["ep"] > 1 else 1
    parts = {
        "dense_state": memory["dense_params"]
        * scale
        / (row["tp"] * row["dp_shard"] * cp),
        "expert_state": memory["expert_params"] * scale / expert_shards,
        "activations": tokens
        * (model["layers"] // pp)
        * memory["activation_bytes_per_token_layer"]
        / 2**30,
        "workspace": memory["workspace_gib"],
        "reserve": memory["reserve_gib"],
    }
    parts["required"] = finite_number(sum(parts.values()), "memory estimate")
    parts["headroom"] = memory["capacity_gib"] - parts["required"]
    return parts
