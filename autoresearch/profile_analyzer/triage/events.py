"""Event selection, stage attribution and sampling for kernel and overlap reports."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, TypeVar

from autoresearch.common.validation import finite_value

from .normalization import contains_any_keyword, normalize_text

TRACE_METADATA_NAMES = {
    "process_name",
    "thread_name",
    "process_sort_index",
    "thread_sort_index",
}
NON_KERNEL_TRACE_CATEGORIES = ("python_function", "cpu_op", "trace")
PYTHON_SCOPE_NAME_PREFIXES = ("python/", "nn.module:")


def coerce_optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def is_trace_metadata_name(name: object) -> bool:
    return str(name) in TRACE_METADATA_NAMES


def is_complete_duration_event(event: dict) -> bool:
    if event.get("ph") != "X":
        return False
    # Some exporters serialize numeric timestamps as strings.
    ts, duration = event.get("ts"), event.get("dur")
    try:
        finite_value(float(ts) if isinstance(ts, str) else ts, "ts")
        return (
            finite_value(
                float(duration) if isinstance(duration, str) else duration, "dur"
            )
            > 0
        )
    except ValueError:
        return False


def is_annotation_event(name: object, category: object) -> bool:
    lowered_name = normalize_text(name).lower()
    lowered_category = normalize_text(category).lower()
    return "annotation" in lowered_category or lowered_name.startswith("## call ")


def is_non_kernel_trace_category(category: object) -> bool:
    lowered_category = normalize_text(category).lower()
    return any(token in lowered_category for token in NON_KERNEL_TRACE_CATEGORIES)


def looks_like_python_scope_name(name: object) -> bool:
    lowered_name = normalize_text(name).lower()
    return ".py(" in lowered_name or lowered_name.startswith(PYTHON_SCOPE_NAME_PREFIXES)


def has_stream_marker(args: dict | None) -> bool:
    trace_args = args or {}
    return "stream" in trace_args or "cuda_stream" in trace_args


def select_heaviest_pid(
    events: Sequence[dict],
    event_filter: Callable[[dict], bool],
    pid_substring: str | None = None,
    preferred_substrings: Iterable[str] = (),
) -> str | None:
    durations: Counter = Counter()
    for event in events:
        if not event_filter(event):
            continue
        pid = str(event.get("pid"))
        if pid_substring and pid_substring not in pid:
            continue
        durations[pid] += float(event["dur"])
    if not durations:
        return None

    for substring in preferred_substrings:
        preferred = [pid for pid in durations if substring in pid]
        if preferred:
            return max(preferred, key=lambda pid: durations[pid])
    return max(durations, key=lambda pid: durations[pid])


COMMUNICATION_WEAK_KEYWORDS = (
    "broadcast",
    "dispatch",
    "combine",
)

MEMORY_STRONG_KEYWORDS = (
    "memcpy",
    "memset",
    "dma",
    "prefetch",
)

MEMORY_WEAK_KEYWORDS = (
    "copy",
    "fill",
)


@dataclass(frozen=True)
class StageAnnotation:
    stage: str
    ts: float
    end_ts: float
    external_id: int | None
    is_gpu: bool


@dataclass(frozen=True)
class StageWindow:
    stage: str
    ts: float
    end_ts: float


@lru_cache(maxsize=65536)
def canonicalize_name(name: str) -> str:
    text = normalize_text(name)
    text = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", text)
    if text.startswith("void ") and text.endswith(")"):
        depth = 0
        split_idx: int | None = None
        for idx in range(len(text) - 1, -1, -1):
            char = text[idx]
            if char == ")":
                depth += 1
            elif char == "(":
                depth -= 1
                if depth == 0:
                    split_idx = idx
                    break
        if split_idx is not None:
            text = text[:split_idx]
    return text


@lru_cache(maxsize=16384)
def is_cuda_launch_event(name: str, cat: str) -> bool:
    lowered_cat = normalize_text(cat).lower()
    if lowered_cat not in {"cuda_runtime", "cuda_driver"}:
        return False
    return "launch" in normalize_text(name).lower()


def is_gpu_kernel_event(
    event: dict, *, stream_name_hints: tuple[str, ...] = ()
) -> bool:
    # Be conservative here: first drop trace metadata / Python scopes /
    # annotations, then only accept entries with clear GPU-kernel markers.
    if not is_complete_duration_event(event):
        return False
    name = normalize_text(event.get("name", ""))
    if is_trace_metadata_name(name):
        return False
    cat = normalize_text(event.get("cat", "")).lower()
    args = event.get("args") or {}
    if is_non_kernel_trace_category(cat):
        return False
    if is_annotation_event(name, cat):
        return False
    if "kernel" in cat or cat.startswith("gpu_"):
        return True
    if looks_like_python_scope_name(name):
        return False
    if not has_stream_marker(args):
        return False
    if not stream_name_hints:
        return True
    # Overlap analysis needs stronger evidence for events identified only by stream.
    lowered = name.lower()
    return lowered.startswith(
        ("void ", "ampere_", "sm80_", "sm90_")
    ) or contains_any_keyword(lowered, stream_name_hints)


def infer_stage_from_annotation_name(name: str) -> str | None:
    lowered = normalize_text(name).lower()
    if not lowered:
        return None
    if "generation_1" in lowered or "decode" in lowered:
        return "decode"
    if "generation_0" in lowered or "prefill" in lowered:
        return "extend"
    return None


def build_stage_annotations(
    raw_events: Sequence[dict],
) -> tuple[
    dict[int, StageAnnotation],
    list[StageWindow],
    list[StageWindow],
]:
    by_external_id: dict[int, StageAnnotation] = {}
    gpu_annotations: list[StageAnnotation] = []
    cpu_annotations: list[StageAnnotation] = []

    def should_replace(current: StageAnnotation, candidate: StageAnnotation) -> bool:
        if candidate.is_gpu != current.is_gpu:
            return candidate.is_gpu
        return (candidate.end_ts - candidate.ts) > (current.end_ts - current.ts)

    for event in raw_events:
        if not is_complete_duration_event(event):
            continue
        category = normalize_text(event.get("cat", "")).lower()
        if category not in {"user_annotation", "gpu_user_annotation"}:
            continue
        stage = infer_stage_from_annotation_name(str(event.get("name", "")))
        if not stage:
            continue
        annotation = StageAnnotation(
            stage=stage,
            ts=float(event.get("ts", 0.0)),
            end_ts=float(event.get("ts", 0.0)) + float(event.get("dur", 0.0)),
            external_id=coerce_optional_int(
                (event.get("args") or {}).get("External id")
            ),
            is_gpu=(category == "gpu_user_annotation"),
        )
        if annotation.external_id is not None:
            existing = by_external_id.get(annotation.external_id)
            if existing is None or should_replace(existing, annotation):
                by_external_id[annotation.external_id] = annotation
        if annotation.is_gpu:
            gpu_annotations.append(annotation)
        else:
            cpu_annotations.append(annotation)

    gpu_annotations.sort(key=lambda item: (item.ts, item.end_ts))
    cpu_annotations.sort(key=lambda item: (item.ts, item.end_ts))
    return (
        by_external_id,
        merge_stage_windows(gpu_annotations),
        merge_stage_windows(cpu_annotations),
    )


def merge_stage_windows(annotations: Sequence[StageAnnotation]) -> list[StageWindow]:
    merged: list[StageWindow] = []
    for annotation in annotations:
        if (
            merged
            and merged[-1].stage == annotation.stage
            and annotation.ts <= merged[-1].end_ts + 1e-3
        ):
            merged[-1] = StageWindow(
                stage=merged[-1].stage,
                ts=merged[-1].ts,
                end_ts=max(merged[-1].end_ts, annotation.end_ts),
            )
            continue
        merged.append(
            StageWindow(
                stage=annotation.stage,
                ts=annotation.ts,
                end_ts=annotation.end_ts,
            )
        )
    return merged


def resolve_stage_from_windows(
    probe_ts: float,
    windows: Sequence[StageWindow],
) -> tuple[str | None, float | None]:
    nearest_stage: str | None = None
    nearest_gap: float | None = None
    for window in windows:
        if window.ts <= probe_ts <= window.end_ts + 1e-3:
            return window.stage, 0.0
        gap = min(abs(probe_ts - window.ts), abs(probe_ts - window.end_ts))
        if nearest_gap is None or gap < nearest_gap:
            nearest_gap = gap
            nearest_stage = window.stage
    return nearest_stage, nearest_gap


def resolve_kernel_stage(
    *,
    kernel_ts: float,
    external_id: int | None,
    annotations_by_external_id: dict[int, StageAnnotation],
    gpu_annotations: Sequence[StageWindow],
    cpu_annotations: Sequence[StageWindow],
) -> str:
    if external_id is not None:
        annotation = annotations_by_external_id.get(external_id)
        if annotation is not None:
            return annotation.stage
    probe_ts = kernel_ts + 1e-3
    nearest_stage: str | None = None
    nearest_gap: float | None = None
    for windows in (gpu_annotations, cpu_annotations):
        stage, gap = resolve_stage_from_windows(probe_ts, windows)
        if gap == 0.0 and stage is not None:
            return stage
        if stage is not None and (
            nearest_gap is None or (gap is not None and gap < nearest_gap)
        ):
            nearest_stage = stage
            nearest_gap = gap
    if (
        nearest_stage is not None
        and nearest_gap is not None
        and nearest_gap <= 20_000.0
    ):
        return nearest_stage
    return "all"


def build_correlation_external_lookup(raw_events: Sequence[dict]) -> dict[int, int]:
    lookup: dict[int, int] = {}
    for event in raw_events:
        args = event.get("args", {}) or {}
        correlation = coerce_optional_int(args.get("correlation"))
        external_id = coerce_optional_int(args.get("External id"))
        if correlation is not None and external_id is not None:
            lookup[correlation] = external_id
    return lookup


class StagedKernel(Protocol):
    canonical_name: str
    stage: str
    ts: float


Event = TypeVar("Event", bound=StagedKernel)


def group_by_stage(
    events: Sequence[Event], default_stage: str
) -> dict[str, list[Event]]:
    groups: dict[str, list[Event]] = defaultdict(list)
    for event in events:
        stage = default_stage if default_stage != "all" else (event.stage or "all")
        groups[stage].append(event)
    return dict(groups)


def sample_by_name(
    events: Sequence[Event],
    *,
    tie_breaker: Callable[[Event], int | str],
    limit: int = 16,
) -> list[Event]:
    """Sample evenly within each kernel name, retaining both ends when possible."""
    if limit <= 0:
        return list(events)
    groups: dict[str, list[Event]] = defaultdict(list)
    for event in events:
        groups[event.canonical_name].append(event)
    sampled: list[Event] = []
    for name in sorted(groups):
        items = groups[name]
        if len(items) <= limit:
            sampled.extend(items)
        elif limit == 1:
            sampled.append(items[0])
        else:
            for index in range(limit):
                sampled.append(items[round(index * (len(items) - 1) / (limit - 1))])
    sampled.sort(key=lambda event: (event.ts, tie_breaker(event)))
    return sampled
