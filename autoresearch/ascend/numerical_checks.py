"""Independent reference outputs and gradient validation."""

import math

from autoresearch.common.validation import finite_number, finite_value

from .inputs import vector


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
