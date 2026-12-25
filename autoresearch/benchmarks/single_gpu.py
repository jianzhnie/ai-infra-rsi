# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-device BF16 workloads shared by CUPTI and graph replay."""

from functools import partial

from .evidence import FORMAT, TOLERANCES, summarize, validate_witness
from .recording import environment, save_record, witness

MATMUL_CASES = (
    ("compute-bound", "compute-bound", 4096, 4096, 4096),
    ("small-M", "decode-GEMM", 16, 16384, 8192),
)


def run_cases(timer, *, rotation_bytes=None, warmup, output=None, inner=1, replays=1):
    """The graph timer returns whole event intervals, CUPTI returns ms per invocation."""
    method = "graph" if rotation_bytes is not None else "cupti"
    cases = []
    for name, replay_name, m, n, k in MATMUL_CASES:
        slots = 1
        if rotation_bytes is not None:
            slots = max(2, -(-rotation_bytes // (k * n * 2)))
            name = replay_name
        local = _measure(timer, method, m, n, k, slots)
        cases.append(
            {
                "case_id": name,
                "m": m,
                "n": n,
                "k_per_rank": k,
                "seed": 0,
                "layout": "NN",
                "timer": {
                    "method": method,
                    "warmup": warmup,
                    "inner": inner,
                    "replays": replays,
                    "slots": slots,
                    "rounds": len(local["elapsed_ms"]),
                },
                "variants": [{"name": "torch_mm", "ranks": [local]}],
            }
        )
    raw = {"format": FORMAT, "environment": environment(1), "cases": cases}
    if output is not None:
        save_record(output, raw)
        return

    import pandas as pd

    rows = []
    for case in summarize(raw)["cases"]:
        (variant,) = case["variants"]
        row = {
            "case": case["case_id"],
            "shape": f"{case['m']}x{case['n']}x{case['k_per_rank']}",
        }
        if rotation_bytes is not None:
            row["slots"] = case["timer"]["slots"]
        rows.append(
            {
                **row,
                "us": variant["latency_us"]["median"],
                "tflops": variant["tflops"],
                "gbps": variant["logical_gbps"],
            }
        )
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def _measure(timer, method, m, n, k, slots):
    # The generator and allocator are local to this shape. The timer owns no weights.
    import torch

    generator = torch.Generator(device="cuda").manual_seed(0)

    def rand(rows, cols):
        return torch.randn(
            rows, cols, dtype=torch.bfloat16, device="cuda", generator=generator
        )

    a = rand(m, k)
    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    calls = []
    checks = []
    for slot in range(slots):
        weight = rand(k, n)
        call = partial(torch.mm, a, weight, out=out)
        call()
        # Promote the exact BF16 operands. The template's old BF16 self-comparison
        # could miss a common error in both calls.
        ref = torch.mm(a.float(), weight.float())
        check = witness(out, ref, slot, method, m)
        validate_witness(check, slot, 0, m, m, n, *TOLERANCES[method])
        checks.append(check)
        del ref
        calls.append(call)
    out.fill_(float("nan"))
    samples = timer(calls)
    # All calls share one output. Only the last slot survives a complete round.
    checks[-1] = witness(out, torch.mm(a.float(), weight.float()), slots - 1, method, m)
    validate_witness(checks[-1], slots - 1, 0, m, m, n, *TOLERANCES[method])
    return {"rank": 0, "elapsed_ms": samples, "checks": checks}
