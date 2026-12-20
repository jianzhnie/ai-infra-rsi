"""Small, explicit migration probes. Run from a repository checkout."""

import argparse
import ast
import difflib
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median

from autoresearch.common.validation import finite_number, finite_value, required_text


def count(x, zero=False):
    if type(x) is not int or x < (0 if zero else 1):
        raise ValueError("invalid integer or count")
    return x


def vector(x):
    if not isinstance(x, list) or not x:
        raise ValueError("expected nonempty array")
    return [finite_value(v, "sample") for v in x]


def audit(root):
    base = Path(required_text(root, "root"))
    if not base.is_dir():
        raise ValueError("missing source directory")
    pattern = re.compile(
        r"torch\.cuda|\.cuda\(|CUDAExtension|nvcc|CUDA_HOME|__global__|__shfl|__syncthreads|inline_asm|num_warps|tl\.dot|nccl|nvshmem|cutlass|cublas|cudnn|cudaStream|cudaMemcpy",
        re.I,
    )
    hits = []
    scanned = 0
    for path in sorted(base.rglob("*")):
        if (
            path.is_symlink()
            or not path.is_file()
            or path.suffix
            not in {
                ".py",
                ".cc",
                ".cpp",
                ".c",
                ".h",
                ".cu",
                ".cuh",
                ".hpp",
                ".cmake",
                ".txt",
                ".sh",
            }
        ):
            continue
        scanned += 1
        with path.open(encoding="utf8", errors="replace") as f:
            for n, line in enumerate(f, 1):
                if match := pattern.search(line):
                    hits.append([str(path.relative_to(base)), n, match[0]])
    if not scanned:
        raise ValueError("no source files")
    return {"files": scanned, "hits": hits}


def environment():
    packages = {}
    for name in ["torch", "torch-npu", "triton", "triton-ascend"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    missing = [name for name in ("torch", "torch-npu") if not packages[name]]
    return {
        "system": platform.platform(),
        "python": sys.version,
        "packages": packages,
        "cann": os.getenv("ASCEND_HOME_PATH"),
        "visible": os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
        "status": "not_run" if missing else "passed",
        "reason": f"missing packages: {', '.join(missing)}" if missing else "",
    }


def probe(device, dtype, backward):
    count(device, True)
    if dtype not in ("float32", "float16", "bfloat16") or type(backward) is not bool:
        raise ValueError("invalid probe")
    case = {"device": device, "dtype": dtype, "backward": backward, "shape": [16, 16]}
    try:
        import torch
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "torch_npu"}:
            raise
        return {**case, "status": "not_run", "reason": str(exc)}
    if not torch.npu.is_available() or device >= torch.npu.device_count():
        return {**case, "status": "not_run", "reason": f"NPU {device} unavailable"}
    torch.npu.set_device(device)
    x = torch.ones(
        case["shape"],
        dtype={
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[dtype],
        device=f"npu:{device}",
        requires_grad=backward,
    )
    y = x @ x
    errors = [(y - 16).abs().max().item()]
    if backward:
        y.sum().backward()
        errors.append((x.grad - 32).abs().max().item())
    return {
        **case,
        "chip": torch.npu.get_device_name(device),
        "errors": errors,
        "status": "passed" if all(v == 0 for v in errors) else "failed",
    }


def extract(path, function):
    src = Path(path).read_text()
    (fn,) = [
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function
    ]
    return {
        "signature": ast.unparse(fn.args),
        "calls": [ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)],
        "returns": [ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Return)],
        "sha256": hashlib.sha256(src.encode()).hexdigest(),
    }


def reference(op, **data):
    if op == "rmsnorm":
        x = vector(data["x"])
        w = vector(data["weight"])
        scale = math.sqrt(
            math.fsum(v * v for v in x) / len(x) + finite_number(data["eps"], "eps")
        )
        return {"output": [a / scale * b for a, b in zip(x, w, strict=True)]}
    if op != "attention":
        raise ValueError("unknown oracle")
    rows = list(
        zip(vector(data["logits"]), vector(data["values"]), data["keep"], strict=True)
    )
    if not all(type(k) is bool for _, _, k in rows):
        raise ValueError("boolean mask required")
    peak = max(s for s, _, k in rows if k)
    weights = [(math.exp(s - peak), v) for s, v, k in rows if k]
    return {
        "output": math.fsum(p * v for p, v in weights)
        / math.fsum(p for p, _ in weights)
    }


def patch(source):
    """AST columns are byte offsets. Preserve comments and unmodified lines."""
    tree = ast.parse(required_text(source, "source"))
    lines = source.encode().splitlines(keepends=True)
    edits = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr
            in {
                "synchronize",
                "set_device",
                "current_stream",
                "Stream",
                "Event",
                "is_available",
                "device_count",
                "empty_cache",
            }
            and ast.unparse(node.value) == "torch.cuda"
        ):
            target, replacement = node.value, b"torch.npu"
        elif (
            isinstance(node, ast.keyword)
            and node.arg == "device"
            and isinstance(node.value, ast.Constant)
            and node.value.value == "cuda"
        ):
            target, replacement = node.value, b'"npu"'
        else:
            continue
        if target.lineno == target.end_lineno:
            edits.append(
                (
                    target.lineno - 1,
                    target.col_offset,
                    target.end_col_offset,
                    replacement,
                )
            )
    for i, start, end, replacement in sorted(edits, reverse=True):
        lines[i] = lines[i][:start] + replacement + lines[i][end:]
    proposed = b"".join(lines).decode()
    ast.parse(proposed)
    diff = difflib.unified_diff(
        source.splitlines(True), proposed.splitlines(True), "a/model.py", "b/model.py"
    )
    return {"proposed": proposed, "diff": "".join(diff), "edits": len(edits)}


def grid(elements, tile, cores):
    n = count(elements, True)
    tiles = (n + count(tile) - 1) // tile
    return {
        "tile": tile,
        "tiles": tiles,
        "grid": min(tiles, count(cores)),
        "last": (n - 1) % tile + 1 if n else 0,
    }


def tiling(
    elements, cores, ub_bytes, reserved, bytes_per_element, buffers, alignment_elements
):
    available = count(ub_bytes) - count(reserved, True)
    size = count(bytes_per_element) * count(buffers)
    tile = available // size // count(alignment_elements) * alignment_elements
    return dict(**grid(elements, tile, cores), used=tile * size + reserved)


def transpose(send):
    if (
        not isinstance(send, list)
        or not send
        or any(not isinstance(row, list) or len(row) != len(send) for row in send)
    ):
        raise ValueError("expected square matrix")
    return [[count(v, True) for v in row] for row in zip(*send, strict=True)]


def splits(send, hidden):
    recv = transpose(send)
    counts = [[v * count(hidden) for v in row] for row in recv]
    return {
        "recv": recv,
        "recv_elements": counts,
        "offsets": [[sum(row[:i]) for i in range(len(row))] for row in counts],
    }


def protocol(mode, events):
    order = {
        "push": "write visible notify consume ack reuse",
        "pull": "write notify read_done ack reuse",
    }[mode].split()
    state = {}
    for i, row in enumerate(events):
        key = required_text(row["buffer"], "buffer")
        gen, idx = state.get(key, (0, 0))
        if count(row["generation"], True) != gen or row["event"] != order[idx]:
            return {"status": "failed", "position": i, "expected": [gen, order[idx]]}
        state[key] = (gen + 1, 0) if idx + 1 == len(order) else (gen, idx + 1)
    return {
        "status": "passed"
        if state and all(idx == 0 for _, idx in state.values())
        else "failed",
        "buffers": len(state),
    }


def compare(expected, actual, atol, rtol):
    a = finite_number(atol, "atol", allow_zero=True)
    r = finite_number(rtol, "rtol", allow_zero=True)
    pairs = list(zip(vector(expected), vector(actual), strict=True))
    errors = [abs(x - y) for x, y in pairs]
    bad = [
        i
        for i, (x, y) in enumerate(pairs)
        if abs(x - y) > finite_value(a + r * abs(x), "limit")
    ]
    return {
        "status": "failed" if bad else "passed",
        "max_abs": max(errors),
        "first": bad[0] if bad else None,
        "violations": len(bad),
    }


def backward(expected, actual, atol, rtol):
    if (
        not isinstance(expected, dict)
        or not expected
        or not isinstance(actual, dict)
        or expected.keys() != actual.keys()
    ):
        raise ValueError("gradient keys differ or empty")
    gradients = {k: compare(v, actual[k], atol, rtol) for k, v in expected.items()}
    return {
        "status": "passed"
        if all(g["status"] == "passed" for g in gradients.values())
        else "failed",
        "gradients": gradients,
    }


def distributed(send, recv, expected, actual):
    planned = transpose(send)
    transpose(recv)
    if (
        len(recv) != len(send)
        or not isinstance(expected, list)
        or not isinstance(actual, list)
        or len(expected) != len(send)
        or len(actual) != len(send)
    ):
        raise ValueError("rank count mismatch")

    def slots(row):
        if not isinstance(row, list):
            raise ValueError("expected slot list")
        return Counter(required_text(s, "slot") for s in row)

    mismatches = [
        {"src": src, "dst": dst, "expected": value, "actual": recv[dst][src]}
        for dst, row in enumerate(planned)
        for src, value in enumerate(row)
        if value != recv[dst][src]
    ]
    differences = []
    for rank, (a, b) in enumerate(zip(expected, actual, strict=True)):
        want, got = slots(a), slots(b)
        if want != got:
            differences.append(
                {"rank": rank, "missing": dict(want - got), "extra": dict(got - want)}
            )
    return {
        "status": "failed" if mismatches or differences else "passed",
        "bad_ranks": [item["rank"] for item in differences],
        "counts_match": not mismatches,
        "count_mismatches": mismatches,
        "slot_mismatches": differences,
    }


def duration(intervals):
    end = None
    total = 0
    for start, stop in sorted(intervals):
        if finite_value(stop, "end") <= finite_value(start, "start"):
            raise ValueError("nonpositive interval")
        total += max(0, stop - max(start, end if end is not None else start))
        end = max(stop, end if end is not None else stop)
    return total


def profile(ranks, unit):
    if not ranks or unit not in ("ns", "us", "ms"):
        raise ValueError("missing ranks or unit")
    result = {}
    for rank, row in ranks.items():
        c, m = row["compute"], row["comm"]
        if not isinstance(c, list) or not isinstance(m, list) or not c + m:
            raise ValueError("missing intervals")
        busy = duration(c + m)
        compute = duration(c)
        comm = duration(m)
        result[rank] = {
            "compute": compute,
            "comm": comm,
            "overlap": compute + comm - busy,
            "exposed": busy - compute,
        }
    return {"unit": unit, "ranks": result}


def typical(values):
    data = vector(values)
    if len(data) < 3 or min(data) <= 0:
        raise ValueError("need at least three positive samples")
    return median(data)


def benchmark_candidates(
    names, *, build, verify, synchronize, memory, budget, max_bytes, warmup=3, repeat=10
):
    """Run trusted target callbacks. Never import a runner from a JSON input."""
    if (
        not isinstance(names, list)
        or not names
        or len(names) > count(budget)
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid trial list or budget")
    count(max_bytes)
    count(warmup, True)
    if count(repeat) < 3:
        raise ValueError("need at least three measurements")
    for name in names:
        required_text(name, "name")
    samples = []
    for name in names:
        fn = build(name)
        output = fn()
        synchronize()
        correct = verify(output)
        del output
        if type(correct) is not bool:
            raise ValueError("verification must return bool")
        row = {"name": name, "correct": correct, "ms": []}
        samples.append(row)
        if correct:
            for _ in range(warmup):
                fn()
            synchronize()
            memory.reset()
            for _ in range(repeat):
                start = time.perf_counter_ns()
                output = fn()
                synchronize()
                row["ms"].append((time.perf_counter_ns() - start) / 1e6)
                del output
            row["peak_bytes"] = count(memory.peak(), True)
        del fn
    return {"candidates": samples, "budget": budget, "max_bytes": max_bytes}


def tune(budget, max_bytes, candidates):
    count(max_bytes)
    if len(candidates) > count(budget):
        raise ValueError("trial budget exceeded")
    ranking = []
    seen = set()
    for row in candidates:
        name = required_text(row["name"], "name")
        if name in seen or type(row["correct"]) is not bool:
            raise ValueError("duplicate trial or invalid correctness")
        seen.add(name)
        if row["correct"] and count(row["peak_bytes"], True) <= max_bytes:
            ranking.append((typical(row["ms"]), name))
    ranking.sort()
    return {
        "status": "passed" if ranking else "failed",
        "ranking": ranking,
        "rejected": sorted(seen - {n for _, n in ranking}),
    }


def regression(baseline, candidate, direction, max_regression_pct):
    before, after = typical(baseline), typical(candidate)
    loss = {"lower": 1, "higher": -1}[direction] * (after - before) * 100 / before
    limit = finite_number(max_regression_pct, "limit", allow_zero=True)
    return {
        "status": "failed" if loss > limit else "passed",
        "baseline": before,
        "candidate": after,
        "regression_pct": loss,
    }


def report(revision, required, results):
    required_text(revision, "revision")
    if (
        not isinstance(required, list)
        or not required
        or len(set(required)) != len(required)
        or not set(required) <= set(TASKS) - {"migration-report"}
        or not isinstance(results, dict)
        or set(results) - set(required)
    ):
        raise ValueError("invalid acceptance scope")
    lines = [
        f"# Migration {revision}",
        "",
        "| Skill | Status | Evidence | Input SHA-256 |",
        "| --- | --- | --- | --- |",
    ]
    states = []
    for name in required:
        digest = "-"
        status = "not_run"
        if name in results:
            row = json.loads(Path(results[name]).read_text())
            status = row["status"]
            digest = row["input_sha256"]
            if (
                row["skill"] != name
                or row["revision"] != revision
                or status not in ("passed", "failed", "not_run")
                or not re.fullmatch(r"[0-9a-f]{64}", row["input_sha256"])
            ):
                raise ValueError("unmatched evidence")
        states.append(status)
        lines.append(
            f"| {name} | {status} | {results.get(name, 'missing')} | {digest} |"
        )
    overall = max(states, key=["passed", "not_run", "failed"].index)
    lines.extend(["", f"Selected checks: **{overall}**"])
    return {
        "status": overall,
        "markdown": "\n".join(lines),
    }


TASKS = {
    "gpu-dependency-audit": audit,
    "ascend-environment-check": environment,
    "ascend-capability-check": probe,
    "algorithm-extraction": extract,
    "reference-implementation": reference,
    "pytorch-to-ascend": patch,
    "triton-to-ascend": grid,
    "cuda-to-ascendc": tiling,
    "nccl-to-hccl": splits,
    "shmem-migration": protocol,
    "kernel-correctness": compare,
    "backward-validation": backward,
    "distributed-validation": distributed,
    "ascend-profiling": profile,
    "kernel-autotuning": tune,
    "performance-regression": regression,
    "migration-report": report,
}


def run(skill, config):
    if not isinstance(config, dict):
        raise ValueError("configuration must be a JSON object")
    args = dict(config)
    revision = required_text(args.get("revision", "example"), "revision")
    if skill != "migration-report":
        args.pop("revision", None)
    digest = hashlib.sha256(
        json.dumps(config, allow_nan=False, sort_keys=True).encode()
    ).hexdigest()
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
        result = run(args.skill, json.loads(args.config.read_text()))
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
