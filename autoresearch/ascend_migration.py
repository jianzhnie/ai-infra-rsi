"""Ascend migration CLI, task registry and evidence reports."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from autoresearch.ascend.communication import distributed, protocol
from autoresearch.ascend.device_probes import (
    environment,
    probe,
    validate_environment,
    validate_probe,
)
from autoresearch.ascend.hccl_exchange import replay_hccl, splits
from autoresearch.ascend.inputs import input_digest
from autoresearch.ascend.kernel_planning import (
    benchmark_candidates as benchmark_candidates,
)
from autoresearch.ascend.kernel_planning import grid, tiling, tune
from autoresearch.ascend.measurements import profile, regression
from autoresearch.ascend.numerical_checks import backward, compare, reference
from autoresearch.ascend.source_analysis import audit, extract, patch
from autoresearch.common.json_io import read_json
from autoresearch.common.validation import exact_fields, required_text


def report(revision, required, results):
    required_text(revision, "revision")
    if not isinstance(required, list) or not required or not isinstance(results, dict):
        raise ValueError("invalid acceptance scope")
    checks = []
    seen = set()
    files = {}
    for item in required:
        digest = None
        config = None
        if isinstance(item, str):
            # Legacy reports identify one result per skill without pinning inputs.
            case = name = item
        else:
            exact_fields(item, {"id", "skill", "config"}, "required case")
            case = required_text(item["id"], "case id")
            name = required_text(item["skill"], "skill")
            config = read_json(Path(required_text(item["config"], "config")))
            if not isinstance(config, dict) or config.get("revision") != revision:
                raise ValueError(f"{case}: config revision mismatch")
            digest = input_digest(config)
        if name not in TASKS or name == "migration-report":
            raise ValueError("invalid acceptance scope")
        if case in seen:
            raise ValueError(f"duplicate case: {case}")
        seen.add(case)
        check = {
            "id": case,
            "skill": name,
            "evidence": results.get(case),
            "input_sha256": digest,
            "pinned": digest is not None,
            "status": "not_run",
            "reason": "missing evidence",
        }
        if case in results:
            receipt = Path(required_text(results[case], "evidence"))
            info = receipt.stat()
            identity = (info.st_dev, info.st_ino)
            if identity in files:
                raise ValueError(f"{case}: reused evidence from {files[identity]}")
            files[identity] = case
            row = read_json(receipt)
            if (
                not isinstance(row, dict)
                or row.get("skill") != name
                or row.get("revision") != revision
                or row.get("status") not in ("passed", "failed", "not_run")
                or not isinstance(row.get("input_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", row["input_sha256"])
                or (digest is not None and digest != row["input_sha256"])
            ):
                raise ValueError(f"{case}: unmatched evidence")
            if config is not None and row["status"] == "passed":
                check.update(verify_pass(name, config, row))
            check.update(
                status=row["status"],
                input_sha256=row["input_sha256"],
                reason=row.get("reason", ""),
            )
        checks.append(check)
    if results.keys() - seen:
        raise ValueError("unexpected evidence outside acceptance scope")
    overall = max(
        (c["status"] for c in checks), key=["passed", "not_run", "failed"].index
    )
    lines = [
        f"# Migration {revision}",
        "",
        "| Case | Skill | Status | Evidence | Input SHA-256 | Pinned | Verification | Reason |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for check in checks:
        cells = [
            check["id"],
            check["skill"],
            check["status"],
            check["evidence"] or "missing",
            check["input_sha256"] or "-",
            "yes" if check["pinned"] else "no",
            check.get("verification", "-"),
            check["reason"],
        ]
        escaped = [
            " ".join(str(value).splitlines()).replace("|", r"\|") for value in cells
        ]
        lines.append("| " + " | ".join(escaped) + " |")
    if any("performance" in check for check in checks):
        lines.extend(
            [
                "",
                "| MoE case | Steps | P50 (ms) | P99 (ms) | P99.9 (ms) | Max (ms) | Slowest step (0-based) | tokens/s | Soak (s) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for check in checks:
            if perf := check.get("performance"):
                seconds = check["soak_ms"] / 1000 if "soak_ms" in check else "not_run"
                label = " ".join(check["id"].splitlines()).replace("|", r"\|")
                lines.append(
                    f"| {label} | {perf['steps']} | {perf['p50_ms']:.3f} | {perf['p99_ms']:.3f} | "
                    f"{perf['p999_ms']:.6f} | {perf['max_ms']:.3f} | {perf['slowest_step']} | "
                    f"{perf['tokens_per_second']:.1f} | {seconds} |"
                )
    lines.extend(["", f"Selected checks: **{overall}**"])
    return {"status": overall, "checks": checks, "markdown": "\n".join(lines)}


REPLAYABLE = {
    "reference-implementation": reference,
    "pytorch-to-ascend": patch,
    "triton-to-ascend": grid,
    "cuda-to-ascendc": tiling,
    "shmem-migration": protocol,
    "kernel-correctness": compare,
    "backward-validation": backward,
    "distributed-validation": distributed,
    "ascend-profiling": profile,
    "kernel-autotuning": tune,
    "performance-regression": regression,
}

TASKS = {
    "gpu-dependency-audit": audit,
    "ascend-environment-check": environment,
    "ascend-capability-check": probe,
    "algorithm-extraction": extract,
    "nccl-to-hccl": splits,
    **REPLAYABLE,
    "migration-report": report,
}


def verify_pass(name, config, row):
    """Only replay deterministic, self-contained cases. Never launch a probe."""
    args = {k: v for k, v in config.items() if k != "revision"}
    if name == "nccl-to-hccl" and config.get("mode") == "hccl":
        return {"verification": "exchange", **replay_hccl(config, row)}
    if row.get("reason", "") != "":
        raise ValueError(f"{name}: unexpected failure reason")
    if name == "ascend-capability-check":
        validate_probe(args, row)
    elif name == "ascend-environment-check":
        if args:
            raise ValueError("Unexpected environment parameters")
        validate_environment(row)
    elif name in REPLAYABLE or name == "nccl-to-hccl":
        if input_digest(run(name, config)) != input_digest(row):
            raise ValueError(f"{name}: result differs from offline replay")
        return {"verification": "recomputed"}
    else:
        # The referenced source tree need not be present on the report host.
        return {"verification": "identity_only"}
    return {"verification": "observations"}


def run(skill, config):
    if not isinstance(config, dict):
        raise ValueError("configuration must be a JSON object")
    args = dict(config)
    revision = required_text(args.get("revision", "example"), "revision")
    if skill != "migration-report":
        args.pop("revision", None)
    digest = input_digest(config)
    result = TASKS[skill](**args)
    json.dumps(result, allow_nan=False)
    return {
        "skill": skill,
        "revision": revision,
        "input_sha256": digest,
        "status": "passed",
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill", choices=TASKS)
    parser.add_argument("config", type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    try:
        if args.markdown and args.skill != "migration-report":
            raise ValueError("markdown requires migration-report")
        result = run(args.skill, read_json(args.config))
        if result.get("mode") != "hccl" or int(os.getenv("RANK", "0")) == 0:
            print(
                result["markdown"]
                if args.markdown
                else json.dumps(result, allow_nan=False, ensure_ascii=False)
            )
        return {"passed": 0, "failed": 1, "not_run": 2}[result["status"]]
    except (
        OSError,
        TypeError,
        ValueError,
        KeyError,
        RuntimeError,
        ImportError,
        SyntaxError,
        ArithmeticError,
        AttributeError,
    ) as exc:
        print(f"{args.skill}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
