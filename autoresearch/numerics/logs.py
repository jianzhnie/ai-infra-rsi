# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# docs/skill-catalog.md file.

"""Read TorchTitan activation logs without importing torch."""

import re
from dataclasses import dataclass, field
from pathlib import Path

STAT_FIELDS = ("Shape", "L1 norm", "L2 norm", "Min", "Max", "Mean")


@dataclass
class OpEntry:
    """One captured op parsed from a numerics log file.

    Attributes:
        key: ``module_fqn/op_N_opname`` identifier from the ``[...]``
            header line. Used as the primary matching key.
        stats: Per-stat string values (Shape, L2 norm, Min, Max, Mean, and
            optionally legacy L1 norm). Stored as strings so we can preserve
            formatting and detect non-numeric mismatches (e.g. shape).
        phase: ``"forward"`` or ``"backward"`` from the ``Phase:`` line.
            Forward is the default when the log omits the line.
        location: Source location like ``common/attention.py:534`` from
            the ``Location:`` line. Surfaced in the HTML for navigation.
    """

    key: str
    stats: dict[str, str] = field(default_factory=dict)
    phase: str = "forward"
    location: str = ""
    # DebugMode norm hash of the op result.  Empty for in-place ops
    # (no result) and for logs that predate the hash fields.  Stored
    # as a single string — comma-separated when the op returns a tuple.
    output_hash: str = ""
    # Comma-separated norm hashes of input tensors, captured *before*
    # the op runs.  Useful for detecting in-place mutations: comparing
    # an op's ``input_hashes`` against the previous op's
    # ``input_hashes`` for the same tensor surfaces the change even
    # when ``output_hash`` is empty.
    input_hashes: str = ""
    # Semicolon-separated producing capture key per input tensor,
    # aligned positionally with ``input_hashes``.  Empty positions
    # mean the input came from outside the captured op stream
    # (uncaptured intermediate, parameter, dataloader).  Used to render
    # "produced by <op>" tooltips in the HTML.
    input_producers: str = ""


_CAPTURE_FIELDS = {
    *STAT_FIELDS,
    "Location",
    "Phase",
    "Output hash",
    "Input hashes",
    "Input producers",
}


def parse_log(path: str | Path) -> tuple[list[OpEntry], set[str]]:
    """Parse an activation log file.

    The file format is the one produced by
    ``activation_tracer.dump_captures_to_file``: a small header (total
    count, optional ``Excluded ops dispatched:`` line) followed by a
    sequence of op blocks. Each op block begins with a ``[key]``
    header on its own line, followed by indented stat lines
    (``Shape:``, ``L1 norm:``, etc.), and optionally ``Location:`` and
    ``Phase:`` lines. Anything else is ignored.

    Args:
        path: Path to the log file (typically
            ``{dump_folder}/numerics/rank_{rank}_activations.log``).

    Returns:
        Tuple of ``(entries, skipped_excluded_ops)``.
        Entries are in the order they appear in the file (the
        op-dispatch order during the captured step, which is meaningful
        for the matching passes in ``match_entries``).
        ``skipped_excluded_ops`` is the set of op names that dispatched
        but were dropped during capture because they live in
        ``_EXCLUDED_OPS``; empty if the log doesn't carry the header
        line.
    """
    entries: list[OpEntry] = []
    skipped: set[str] = set()
    current: OpEntry | None = None
    with open(path, encoding="utf-8") as f:
        seen = set()
        for line_number, line in enumerate(f, start=1):
            m = re.match(r"^\[(.+)\]", line)
            if m:
                if current:
                    entries.append(current)
                current = OpEntry(key=m.group(1))
                seen.clear()
            elif line.startswith("Excluded ops dispatched:"):
                payload = line.partition(":")[2].strip()
                if payload and payload != "(none)":
                    skipped.update(
                        op.strip() for op in payload.split(",") if op.strip()
                    )
            elif current:
                label, separator, value = line.strip().partition(":")
                if not separator or label not in _CAPTURE_FIELDS:
                    continue
                if label in seen:
                    raise ValueError(
                        f"{path}:{line_number}: duplicate {label} in [{current.key}]"
                    )
                seen.add(label)
                value = value.strip()
                if label in STAT_FIELDS:
                    if value:
                        current.stats[label] = value
                elif label == "Location":
                    current.location = value
                elif label == "Phase":
                    current.phase = value
                elif label == "Output hash":
                    current.output_hash = value
                elif label == "Input hashes":
                    current.input_hashes = value
                elif label == "Input producers":
                    current.input_producers = value
    if current:
        entries.append(current)
    return entries, skipped
