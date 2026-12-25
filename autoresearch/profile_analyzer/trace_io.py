# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch trace file conventions shared by streaming and whole-file readers."""

import gzip
import hashlib
import json
import os
import re
from contextlib import contextmanager
from io import TextIOWrapper

from autoresearch.common.json_io import strict_decoder


def stat_key(path):
    st = os.stat(path)
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


@contextmanager
def original_file(path, rank, expected=None):
    """Bind the original bytes to the parse and detect concurrent changes."""
    before = stat_key(path)
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    checksum = digest.hexdigest()
    if expected is not None and checksum != expected:
        raise ValueError(f"Trace SHA-256 mismatch for rank {rank}")
    yield checksum
    if before != stat_key(path):
        raise ValueError("Trace changed while verifying raw evidence")


def is_trace_file(name: str) -> bool:
    return name.endswith((".trace.json", ".trace.json.gz"))


def open_trace(path: str | os.PathLike[str]):
    opener = gzip.open if os.fspath(path).endswith(".gz") else open
    return opener(path, "rb")


def load_trace_json(path: str | os.PathLike[str]) -> dict | list:
    with open_trace(path) as stream:
        return strict_decoder().decode(stream.read().decode("utf-8"))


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


STREAM_CHUNK = 16 << 20
_WS = re.compile(r"[ \t\n\r]*")


def iter_trace(path, top, *, bare=False):
    """Yield traceEvents one at a time; other top-level keys are stored in `top`. Memory stays ~ one chunk."""
    decode = strict_decoder().raw_decode
    buf = ""
    pos = 0
    eof = False
    with TextIOWrapper(open_trace(path), encoding="utf-8") as stream:

        def fill():
            nonlocal buf, pos, eof
            chunk = stream.read(STREAM_CHUNK)
            buf = buf[pos:] + chunk
            pos = 0
            eof = not chunk

        def peek():
            nonlocal pos
            while True:
                pos = _WS.match(buf, pos).end()
                if pos < len(buf):
                    return buf[pos]
                if eof:
                    return ""
                fill()

        def consume(expected):
            nonlocal pos
            if peek() != expected:
                raise ValueError(f"invalid trace json: expected {expected!r}")
            pos += 1

        def value():
            nonlocal pos
            if peek() in ("", ",", "]", "}"):
                raise ValueError("missing trace json value")
            while True:
                try:
                    obj, end = decode(buf, pos)
                except json.JSONDecodeError:
                    if eof:
                        raise
                else:
                    # A number at a chunk boundary can still gain digits or an exponent.
                    if eof or (end < len(buf) and buf[end] not in ".eE"):
                        pos = end
                        return obj
                fill()

        def entries(opening, closing):
            consume(opening)
            if peek() != closing:
                yield None
                while peek() == ",":
                    consume(",")
                    yield None
            consume(closing)

        if bare:
            # torch_npu Level1 exports a bare array. Never accept it as Kineto metadata.
            for _ in entries("[", "]"):
                yield value()
            if peek():
                raise ValueError("trailing data in trace json")
            return

        for _ in entries("{", "}"):
            key = value()
            if not isinstance(key, str):
                raise ValueError("invalid trace json key")
            if key in top:
                raise ValueError(f"Duplicate JSON key: {key!r}")
            consume(":")
            if key == "traceEvents":
                if peek() != "[":
                    raise ValueError("expected a single traceEvents list")
                top[key] = True
                for _ in entries("[", "]"):
                    yield value()
            else:
                top[key] = value()
        if peek():
            raise ValueError("trailing data in trace json")
        if "traceEvents" not in top:
            raise ValueError("not a PyTorch profiler trace: no traceEvents list")
