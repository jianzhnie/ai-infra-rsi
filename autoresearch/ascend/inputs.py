"""Shared Ascend input validation and evidence identity."""

import hashlib
import json

from autoresearch.common.validation import finite_value, nonnegative_integer


def count(x, zero=False):
    return nonnegative_integer(x, "count", positive=not zero)


def vector(x):
    if not isinstance(x, list) or not x:
        raise ValueError("expected nonempty array")
    return [finite_value(v, "sample") for v in x]


def input_digest(config):
    encoded = json.dumps(config, allow_nan=False, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()
