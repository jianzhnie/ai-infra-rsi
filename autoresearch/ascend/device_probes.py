"""Environment inventory and opt-in device checks."""

import importlib.metadata
import os
import platform
import sys

from .inputs import count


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
