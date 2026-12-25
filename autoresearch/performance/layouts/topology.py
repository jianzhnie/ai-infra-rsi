"""HyperParallel row-major group membership and placement across physical nodes."""

from collections import Counter

from autoresearch.common.validation import (
    exact_fields,
    require_list_size,
    required_identifier,
)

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


def validate_topology(topology, search):
    topology = exact_fields(topology, {"rank_nodes", "require_local"}, "topology")
    nodes = topology["rank_nodes"]
    require_list_size(nodes, "rank_nodes", search["world_size"])
    counts = Counter(required_identifier(node, "node") for node in nodes)
    if len(nodes) != search["world_size"] or set(counts.values()) != {
        search["ranks_per_node"]
    }:
        raise ValueError("rank_nodes must cover uniform nodes exactly")
    if not isinstance(topology["require_local"], list):
        raise ValueError("require_local must be a list")
    if any(key not in GROUPS for key in topology["require_local"]):
        raise ValueError("Unknown local group")


def rank_groups(row, edp_shard):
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
    # MeshContext._build_expert_parallel_mesh returns early for EP=1.
    # Retain the public axis names without inventing runtime memberships.
    if row["ep"] == 1:
        result.update(edp_replicate=[], edp_shard=[], ep=[])
    else:
        mesh(pp=pp, edp_replicate=edp // edp_shard, edp_shard=edp_shard, ep=row["ep"])
    return result


def cross_node_counts(groups, nodes):
    return {
        axis: sum(len({nodes[r] for r in group}) > 1 for group in partition)
        for axis, partition in groups.items()
    }
