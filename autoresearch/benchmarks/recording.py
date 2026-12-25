"""Shared device metadata, numerical witnesses and validated raw record export."""

import argparse
import json
from pathlib import Path

from .evidence import TOLERANCES, summarize


def _new_file(value):
    path = Path(value)
    if path.exists() or path.is_symlink():
        raise argparse.ArgumentTypeError(f"Output already exists: {path}")
    if not path.parent.is_dir():
        raise argparse.ArgumentTypeError(f"Missing output directory: {path.parent}")
    return path


def add_output(parser):
    parser.add_argument(
        "--output",
        type=_new_file,
        help="Write a new bf16-gemm-v1 JSON file instead of the summary table",
    )


def save_record(path, raw):
    summarize(raw)
    payload = json.dumps(raw, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as target:
        target.write(payload + "\n")


def environment(world_size):
    import torch

    runtime = (
        f"CUDA {torch.version.cuda}"
        if torch.version.cuda
        else f"HIP {torch.version.hip}"
    )
    return {
        "device": torch.cuda.get_device_name(),
        "device_count": world_size,
        "framework": str(torch.__version__),
        "runtime": runtime,
    }


def witness(output, reference, slot, method, valid_rows):
    """Keep the largest tolerance violation on the device until the final scalar read."""
    import torch

    if (
        output.shape != reference.shape
        or output.dtype != torch.bfloat16
        or reference.dtype != torch.float32
    ):
        raise ValueError("Expected matching BF16 output and FP32 reference")
    atol, rtol = TOLERANCES[method]
    observed = output.float()
    margin = (observed - reference).abs() - reference.abs() * rtol - atol
    # Padding has an exact zero contract. Rank-wide checks run before starting the timer.
    padding = observed[valid_rows:]
    margin[valid_rows:].masked_fill_(
        (padding != 0) | (reference[valid_rows:] != 0), float("inf")
    )
    margin.masked_fill_(
        ~torch.isfinite(reference) | ~torch.isfinite(observed), float("inf")
    )
    index = int(margin.argmax().item())
    return {
        "slot": slot,
        "index": index,
        "reference": reference.flatten()[index].item(),
        "actual": observed.flatten()[index].item(),
    }
