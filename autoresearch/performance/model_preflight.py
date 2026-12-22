"""Check HF configuration and checkpoint key coverage without importing model code."""

from autoresearch.common.validation import (
    exact_fields,
    require_list_size,
    required_text,
)


def _names(values: list, label: str) -> set[str]:
    require_list_size(values, label, 1)
    names = {required_text(value, label) for value in values}
    if len(names) != len(values):
        raise ValueError(f"Duplicate {label}")
    return names


def check_model(spec: dict, config: dict, index: dict) -> dict:
    """Check a declared loader manifest against a real or synthetic HF index."""
    exact_fields(
        spec,
        {
            "model_revision",
            "framework_revision",
            "mode",
            "architecture",
            "expected_config",
            "target_keys",
            "mappings",
        },
        "Model manifest",
    )
    for field in ("model_revision", "framework_revision", "architecture"):
        required_text(spec[field], field)
    if spec["mode"] not in ("training", "serving"):
        raise ValueError("mode must be training or serving")
    expected = spec["expected_config"]
    if not isinstance(expected, dict) or not expected:
        raise ValueError("expected_config requires at least one scalar field")
    if not isinstance(config, dict) or "architectures" not in config:
        raise ValueError("config requires architectures")
    architectures = _names(config["architectures"], "architecture")
    mismatches = []
    if spec["architecture"] not in architectures:
        mismatches.append("architectures")
    for key, value in expected.items():
        required_text(key, "config key")
        if type(value) not in (int, float, str, bool):
            raise ValueError("expected_config entries must be scalar")
        actual = config.get(key)
        if type(actual) is not type(value) or actual != value:
            mismatches.append(key)
    if (
        not isinstance(index, dict)
        or not isinstance(index.get("weight_map"), dict)
        or not index["weight_map"]
    ):
        raise ValueError("index requires a nonempty weight_map")
    weights = index["weight_map"]
    for name, shard in weights.items():
        required_text(name, "checkpoint key")
        required_text(shard, "shard")
    targets = _names(spec["target_keys"], "target key")
    mapped = set()
    consumed = set()
    mappings = spec["mappings"]
    if not isinstance(mappings, list):
        raise ValueError("mappings must be a list")
    for group in mappings:
        exact_fields(group, {"target", "sources"}, "Mapping")
        if required_text(group["target"], "target") in mapped:
            raise ValueError("Duplicate target")
        sources = _names(group["sources"], "source key")
        if consumed & sources:
            raise ValueError("Checkpoint key consumed by multiple mappings")
        consumed.update(sources)
        mapped.add(group["target"])
    # Explicit fused/renamed mappings take priority over same-name matches.
    identity = (targets - mapped) & (weights.keys() - consumed)
    mapped.update(identity)
    consumed.update(identity)
    gaps = {
        "config_mismatches": sorted(mismatches),
        "missing_sources": sorted(consumed - weights.keys()),
        "unmapped_sources": sorted(weights.keys() - consumed),
        "missing_targets": sorted(targets - mapped),
        "unexpected_targets": sorted(mapped - targets),
    }
    tests = [
        "registration",
        "tokenizer_and_positions",
        "load_shapes_and_dtype",
        "reference_logits",
    ]
    if spec["mode"] == "training":
        tests.extend(["loss_and_gradients", "optimizer_update", "checkpoint_resume"])
    else:
        tests.extend(
            ["prefill_decode_cache", "greedy_and_logprobs", "batched_requests"]
        )
    return {
        "model_revision": spec["model_revision"],
        "framework_revision": spec["framework_revision"],
        "mode": spec["mode"],
        "architecture": spec["architecture"],
        "status": "blocked" if any(gaps.values()) else "ready_for_runtime_checks",
        "gaps": gaps,
        "same_name_keys": len(identity),
        "checkpoint_keys": len(weights),
        "shard_count": len(set(weights.values())),
        "runtime_checks": dict.fromkeys(tests, "not_run"),
    }
