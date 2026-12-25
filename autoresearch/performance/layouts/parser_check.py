"""Opt-in offline check with a trusted HyperParallel checkout and Trainer YAML."""

import hashlib
import re
import subprocess
from pathlib import Path

from autoresearch.common.json_io import json_fingerprint, read_json
from autoresearch.common.validation import exact_fields, nonnegative_integer

from .hyperparallel_plan import REVISION, plan_layouts


def check_parser(spec, yaml_path, index, observed_path=None):
    report = plan_layouts(spec)
    nonnegative_integer(index, "index")
    if index >= len(report["plans"]):
        raise ValueError("No plan at index")
    plan = report["plans"][index]
    try:
        from hyper_parallel.distributed.mesh import (
            ParallelTopologySpec,
            resolve_parallel_layout,
        )
        from hyper_parallel.trainer.config import parser
    except ImportError as exc:
        raise ValueError(f"HyperParallel parser unavailable: {exc}") from exc
    root = Path(parser.__file__).resolve().parents[3]
    revision = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    if revision.returncode or revision.stdout.strip() != REVISION:
        raise ValueError("HyperParallel checkout revision mismatch")
    if subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "hyper_parallel"]
    ).returncode:
        raise ValueError("Modified HyperParallel sources")
    config = plan["config"]
    overrides = [
        f"--{section}.{key}={value}"
        for section, fields in config.items()
        for key, value in fields.items()
    ]
    yaml_digest = hashlib.sha256(yaml_path.read_bytes()).hexdigest()
    parsed = parser.load_training_config(yaml_path, overrides)
    if hashlib.sha256(yaml_path.read_bytes()).hexdigest() != yaml_digest:
        raise ValueError("Trainer YAML changed during parsing")
    sections = {
        "accelerator": parsed.accelerator,
        "fsdp_config": parsed.fsdp_config,
        "training": parsed.training,
    }
    for section, fields in config.items():
        for key, expected in fields.items():
            value = vars(sections[section])[key]
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"Parser changed {section}.{key}")
    topology = ParallelTopologySpec.from_config(parsed)
    if topology.vp_size != 1 or parsed.accelerator.encoder_parallel.enabled:
        raise ValueError("Unsupported vocabulary or encoder parallelism")
    actual = resolve_parallel_layout(topology, spec["search"]["world_size"])
    if (
        actual.dp_size != plan["layout"]["dp"]
        or actual.dp_replicate_size != plan["layout"]["dp_replicate"]
    ):
        raise ValueError("Framework DP layout differs from plan")
    receipt = {
        "revision": REVISION,
        "input_sha256": plan["input_sha256"],
        "parser_accepted": True,
        "config": config,
        "yaml_sha256": yaml_digest,
        "runtime_groups": "not_run",
    }
    if observed_path is not None:
        receipt["runtime_groups"] = verify_groups(
            spec, receipt, read_json(observed_path)
        )
    return receipt


def verify_groups(spec, receipt, observed):
    """Bind an independent runtime export to the parsed YAML and selected patch."""
    fields = {"revision", "input_sha256", "config", "yaml_sha256", "groups"}
    exact_fields(observed, fields, "observed groups")
    shared = fields - {"groups"}
    if not isinstance(receipt, dict) or not shared.issubset(receipt):
        raise ValueError("Incomplete parser receipt")
    digest = receipt["yaml_sha256"]
    if (
        receipt.get("parser_accepted") is not True
        or not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        # Python mapping equality would equate true and 1 in nested patches.
        or json_fingerprint({k: receipt[k] for k in shared})
        != json_fingerprint({k: observed[k] for k in shared})
    ):
        raise ValueError("Runtime capture does not match parser receipt")
    evidence = {k: observed[k] for k in fields - {"yaml_sha256"}}
    plan_layouts(spec, {**evidence, "parser_accepted": True})
    return "matched"
