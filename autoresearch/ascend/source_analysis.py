"""Static dependency audit, function extraction and device patch preview."""

import ast
import difflib
import hashlib
import re
from pathlib import Path

from autoresearch.common.validation import required_text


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
