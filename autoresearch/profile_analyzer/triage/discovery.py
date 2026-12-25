"""Select local trace files, stages, tensor-parallel ranks and server metadata."""

import re
from pathlib import Path

from autoresearch.common.json_io import read_json

from .. import trace_io

STAGE_ORDER = {"extend": 0, "prefill": 0, "decode": 1, "all": 2}
TRACE_FILE_IGNORE_NAMES = {
    "server_args.json",
    "metadata.json",
    "config.json",
}


def load_server_args(path: Path) -> dict | None:
    directory = path.parent if path.is_file() else path
    for parent in dict.fromkeys((directory, directory.parent)):
        candidate = parent / "server_args.json"
        if candidate.is_file():
            data = read_json(candidate)
            if not isinstance(data, dict):
                raise ValueError(f"{candidate}: expected a JSON object")
            return data
    return None


def stage_index(stage: str) -> int:
    return STAGE_ORDER.get(stage, 99)


def parse_stage(path: Path) -> str:
    # A specific trace name wins over hints in its ancestors. In particular,
    # "decoder" is a model label, not evidence of a decode window.
    for part in reversed(path.parts[-6:]):
        match = re.search(r"(?:^|[-_])(extend|prefill|decode)(?=[._-]|$)", part.lower())
        if match:
            return "decode" if match[1] == "decode" else "extend"
    return "all"


def _capture_directory(trace: Path) -> Path:
    folder = trace.parent
    if folder.name.lower() in ("prefill", "extend", "decode"):
        return folder.parent
    return folder


def parse_tp_rank(path: Path) -> int | None:
    for pattern in (
        r"(?:^|[_-])tp(\d+)(?:[_.-]|$)",
        r"TP-(\d+)",
        r"(?:^|[_-])rank(\d+)(?:[_.-]|$)",
        r"(?:^|[_-])worker(\d+)(?:[_.-]|$)",
    ):
        match = re.search(pattern, path.name, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def file_looks_like_trace(path: Path) -> bool:
    name = path.name.lower()
    if name in TRACE_FILE_IGNORE_NAMES:
        return False
    if path.is_dir():
        return False
    if trace_io.is_trace_file(name):
        return True
    if not name.endswith((".json", ".json.gz")):
        return False
    try:
        trace = trace_io.load_trace_json(path)
    except (OSError, ValueError, EOFError):
        return False
    if isinstance(trace, dict):
        return isinstance(
            trace.get("traceEvents"), list
        ) and not trace_io.is_display_copy(trace)
    if isinstance(trace, list):
        # A list of per-step metrics is also a list of objects.
        return any(
            isinstance(item, dict) and isinstance(item.get("ph"), str)
            for item in trace[:8]
        )
    return False


def discover_trace_files(
    path: Path,
    *,
    recursive: bool,
) -> list[Path]:
    if path.is_file():
        return [path] if file_looks_like_trace(path) else []

    iterator = path.rglob("*") if recursive else path.iterdir()
    paths = {
        candidate.resolve()
        for candidate in iterator
        if candidate.name.endswith((".json", ".json.gz")) and candidate.is_file()
    }
    candidates = [item for item in paths if file_looks_like_trace(item)]
    candidates.sort(key=lambda item: (item.stat().st_mtime_ns, item))
    return candidates


def discover_trace_targets(path: Path) -> tuple[list[Path], dict | None]:
    if path.is_file():
        return [path], load_server_args(path)

    trace_dir = path
    traces = discover_trace_files(path, recursive=False)
    if not traces:
        traces = discover_trace_files(path, recursive=True)
        if not traces:
            raise FileNotFoundError(f"No trace files found under {path}")
        # Keep sibling prefill/decode directories together, but never fill a
        # missing stage with a different capture's events or server arguments.
        trace_dir = _capture_directory(traces[-1])
        traces = [trace for trace in traces if _capture_directory(trace) == trace_dir]

    non_merged = [trace for trace in traces if not trace.name.startswith("merged-")]
    selected = non_merged or traces
    # Pick the smallest available TP rank, then the newest file per stage.
    by_rank = {trace: parse_tp_rank(trace) for trace in selected}
    rank = min((r for r in by_rank.values() if r is not None), default=None)
    latest_by_stage = {
        parse_stage(trace): trace for trace in selected if by_rank[trace] == rank
    }
    selected = [
        latest_by_stage[stage] for stage in sorted(latest_by_stage, key=stage_index)
    ]
    server_args = load_server_args(trace_dir)
    if server_args is None and trace_dir != path:
        server_args = load_server_args(path)
    return selected, server_args
