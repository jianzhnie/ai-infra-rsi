# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch trace file conventions shared by streaming and whole-file readers."""

import gzip
import json
import os


def is_trace_file(name: str) -> bool:
    return name.endswith((".trace.json", ".trace.json.gz"))


def open_trace(path: str | os.PathLike[str]):
    opener = gzip.open if os.fspath(path).endswith(".gz") else open
    return opener(path, "rb")


def load_trace_json(path: str | os.PathLike[str]) -> dict | list:
    with open_trace(path) as stream:
        return json.load(stream)


def extract_trace_events(trace: object) -> list[dict]:
    """Triage also accepts bare event lists and probes unknown JSON files."""
    events = trace.get("traceEvents") if isinstance(trace, dict) else trace
    return events if isinstance(events, list) else []


def require_trace_events(trace: object) -> list[dict]:
    """Rank analysis and compaction require a trace object with metadata."""
    events = trace.get("traceEvents") if isinstance(trace, dict) else None
    if not isinstance(events, list):
        raise ValueError("not a PyTorch profiler trace: no traceEvents list")
    return events
