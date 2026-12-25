# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# docs/skill-catalog.md file.

"""Align operations and compute diagnostic differences once per pair."""

import math
import re
from collections import defaultdict, deque

from .logs import STAT_FIELDS, OpEntry

DIFF_THRESHOLD = 1e-8


# Leading CamelCase class-name segment in a key, e.g.
# ``FSDPLlama3Model.layers.0...``.  ModTracker (used by the DebugMode
# eager backend) roots FQNs at the wrapped model class, while
# FQNInterpreter (used during traced replay) uses the unprefixed
# ``layers.0...`` form.  The pattern requires the segment to start with
# an uppercase letter and contain another uppercase letter, so common
# all-lowercase attribute names (``layers``, ``feed_forward``) are
# never accidentally stripped.
_ROOT_CLASS_PREFIX_RE = re.compile(r"^[A-Z][A-Za-z0-9_]*[A-Z][A-Za-z0-9_]*\.")


def _strip_root_class_prefix(key: str) -> str:
    """Remove a leading ``ClassName.`` segment from an FQN.

    Backend-agnostic match normalization: the DebugMode eager path
    produces ``FSDPLlama3Model.layers.0.attention.wo/op_0_mm`` while
    the traced path produces ``layers.0.attention.wo/op_0_mm``.
    Stripping the class segment lets them match by key.

    Generalizes across models — ``FSDPQwenModel.``, ``Llama2Model.``,
    etc. are all matched by the same heuristic.
    """
    return _ROOT_CLASS_PREFIX_RE.sub("", key, count=1)


def _fuzzy_key(key: str) -> str:
    """Strip the per-module op counter from a key.

    Example: ``layers.0.w2/op_3_mm`` -> ``layers.0.w2/mm``.

    Used by ``match_entries`` Pass 2: between modes the same module may
    dispatch the same op N times but in different relative order (e.g.
    backward ops are interleaved differently), so the counter ``N`` is
    unstable. Stripping it lets us match by ``module_fqn + op_type``.

    Also strips a leading ``ClassName.`` segment so eager DebugMode
    keys (rooted at the model class) match traced keys (unrooted).
    """
    return _strip_root_class_prefix(re.sub(r"/op_\d+_", "/", key))


def _rel_diff(a_str: str, b_str: str) -> float | None:
    """Symmetric error in [0, 2], with a floor for near-zero summaries."""
    try:
        a, b = float(a_str), float(b_str)
    except ValueError:
        return None
    if not math.isfinite(a) or not math.isfinite(b):
        return 0.0 if a == b else 1.0
    scale = max(abs(a), abs(b), 1e-30)
    # Subtracting opposite signs first can overflow even for finite inputs.
    if (a < 0) != (b < 0):
        return abs(a) / scale + abs(b) / scale
    return abs(a - b) / scale


def _hash_intensity(e_val: str, t_val: str) -> float | None:
    """Max relative diff between two comma-separated hash lists.

    Returns:
        - ``None`` when both sides are empty.
        - ``0.0`` when the strings are identical or numerically equal.
        - ``1.0`` for structural mismatches (different list length, or
          one side empty, or non-numeric tokens that don't match).
        - The largest position-wise relative diff (``_rel_diff``)
          otherwise.

    Used for both the HTML cell coloring intensity and the row classification threshold.
    """
    if not (e_val or t_val):
        return None
    if not e_val or not t_val:
        return 1.0
    if e_val == t_val:
        return 0.0
    ev = [v.strip() for v in e_val.split(",")]
    tv = [v.strip() for v in t_val.split(",")]
    if len(ev) != len(tv):
        return 1.0
    max_rd = 0.0
    for a_s, b_s in zip(ev, tv, strict=True):
        # ``nan`` shows up for async-collective outputs that haven't
        # synced yet. Equal NaN positions have no measurable delta,
        # but _compare_pair marks these rows unverified.
        a_nan = a_s == "nan"
        b_nan = b_s == "nan"
        if a_nan or b_nan:
            if a_nan and b_nan:
                continue
            return 1.0
        rd = _rel_diff(a_s, b_s)
        if rd is None:
            if a_s != b_s:
                return 1.0
            continue
        if rd > max_rd:
            max_rd = rd
    return max_rd


def _finite_readings(entry: OpEntry) -> bool:
    # Shape alone and matching nonfinite readings carry no parity evidence.
    values = [v for label, v in entry.stats.items() if label != "Shape"]
    for hashes in (entry.output_hash, entry.input_hashes):
        if hashes:
            values.extend(hashes.split(","))
    try:
        return bool(values) and all(math.isfinite(float(value)) for value in values)
    except ValueError:
        return False


def _compare_pair(left: OpEntry, right: OpEntry) -> tuple[str, dict[str, float]]:
    diffs = {}
    for field in STAT_FIELDS:
        a, b = left.stats.get(field), right.stats.get(field)
        if a == b:
            continue
        error = _rel_diff(a, b) if a and b and field != "Shape" else None
        diffs[field] = 1.0 if error is None else error
    for field, a, b in (
        ("Output hash", left.output_hash, right.output_hash),
        ("Input hashes", left.input_hashes, right.input_hashes),
    ):
        error = _hash_intensity(a, b)
        if error:
            diffs[field] = error
    changed = left.phase != right.phase or any(
        error > DIFF_THRESHOLD for error in diffs.values()
    )
    if changed:
        return "diff", diffs
    if not _finite_readings(left) or not _finite_readings(right):
        return "unverified", diffs
    return "match", diffs


def match_entries(
    eager: list[OpEntry],
    traced: list[OpEntry],
    overrides: dict[str, str] | None = None,
):
    """Pair up ops between two logs using a four-pass matching strategy.

    Cross-mode comparisons (eager vs aot_fx_trace, etc.)
    can't rely on identical keys: op counters drift when ops are
    interleaved differently, and some ops have different module
    attributions between modes (e.g. gradient accumulation adds may
    surface under different FQNs). The passes progressively relax the
    matching criteria so that ops still get paired:

    Pass 0 — Manual overrides (only if ``overrides`` is provided).
        Force-pairs the named keys regardless of stats / signatures.
        Use this to fix-up specific cases where the FQN scheme drifts
        between runs in a way the automated passes can't recover (e.g.
        an AC-recomputed op surfacing as bare ``feed_forward/op_7_mul``
        in eager but ``layers.2.feed_forward/op_3_mul`` in traced).

    Pass 1 — Exact key match. Catches the bulk of forward ops where
        both runs dispatch the same op in the same module-relative
        order. Most-specific match; runs first to claim the
        "obviously the same op" cases.

    Pass 2 — Fuzzy key match (``module_fqn + op_type``, counter
        stripped via :func:`_fuzzy_key`). Handles ops where the
        per-module sequence number drifts between modes, common for
        backward ops which are interleaved differently.

    Pass 3 — Stats match (``op_type + Shape + output hash``). Last-resort
        match for ops whose module FQN differs between modes (e.g.
        gradient accumulation adds in autograd internals). Identifies
        ops by their tensor signature rather than by name.

    Anything still unmatched is returned with status ``eager_only`` or
    ``traced_only`` so it shows up in the HTML's "only" filter.

    Args:
        eager: Entries from the first log.
        traced: Entries from the second log.
        overrides: Optional ``{eager_key: traced_key}`` dict.  Each
            entry forces a pair regardless of stat similarity; any
            entry whose target key isn't present on the traced side is
            silently ignored (so override files can outlive log
            regenerations).

    Returns:
        List of ``(eager_entry | None, traced_entry | None, status,
        diffs, match_strategy)`` tuples. ``status`` is one of
        ``"match"``, ``"diff"``, ``"unverified"`` (missing or nonfinite
        readings), ``"eager_only"``, ``"traced_only"``.
        ``match_strategy`` records which pass paired the entries:
        ``"override"``, ``"exact"``, ``"fuzzy"``, ``"stats"``, or
        ``""`` for only-side rows. Eager-side entries appear in their
        original log order; ``traced_only`` entries follow at the end
        in their original traced-log order.
    """
    # Queues preserve dispatch order even when several ops share a key.
    # Track indices so repeated signatures are consumed exactly once.
    used = set()
    pairs = {}

    def pair_pass(strategy, left_key, right_key):
        available = defaultdict(deque)
        for j, right in enumerate(traced):
            if j not in used:
                key = right_key(right)
                if key is not None:
                    available[key].append(j)
        for i, left in enumerate(eager):
            if i in pairs:
                continue
            candidates = available.get(left_key(left))
            if candidates:
                j = candidates.popleft()
                used.add(j)
                pairs[i] = (traced[j], strategy)

    if overrides:
        pair_pass("override", lambda e: overrides.get(e.key), lambda e: e.key)

    def automatic(strategy, key):
        def phase_key(entry):
            signature = key(entry)
            return (entry.phase, signature) if signature is not None else None

        pair_pass(strategy, phase_key, phase_key)

    automatic("exact", lambda e: _strip_root_class_prefix(e.key))
    automatic("fuzzy", lambda e: _fuzzy_key(e.key))

    def _stats_key(entry: OpEntry) -> tuple[str, str, str] | None:
        if (
            not entry.stats.get("Shape")
            or not entry.output_hash
            or not _finite_readings(entry)
        ):
            return None
        op_type = (
            _fuzzy_key(entry.key).split("/")[-1] if "/" in entry.key else entry.key
        )
        return (op_type, entry.stats.get("Shape", ""), entry.output_hash)

    automatic("stats", _stats_key)
    results = []
    for i, left in enumerate(eager):
        if i not in pairs:
            results.append((left, None, "eager_only", {}, ""))
            continue
        right, strategy = pairs[i]
        status, diffs = _compare_pair(left, right)
        results.append((left, right, status, diffs, strategy))
    results.extend(
        (None, right, "traced_only", {}, "")
        for j, right in enumerate(traced)
        if j not in used
    )
    return results
