# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parse a PyTorch profiler (kineto) trace into compact numpy arrays, with an on-disk cache.

Stream JSON events by default so duplicate keys are checked without loading the full trace.
A single pass keeps only what the analysis needs: GPU activities (kernels, memcpy, memset) with NCCL
metadata, host frames >= 10 us, kernel-launch API calls, allocator API calls, record_param_comms ops,
and device memory samples.
"""

import hashlib
import json
import logging
import os
import re
import zlib
from contextlib import contextmanager, suppress
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from autoresearch.common.json_io import strict_decoder
from autoresearch.common.validation import (
    finite_value,
    nonnegative_integer,
    required_mapping,
)
from autoresearch.profile_analyzer import taxonomy

from .trace_io import duration_bounds, reject_display_copy, require_trace_events
from .trace_io import is_trace_file as is_trace_file
from .trace_io import iter_trace as iter_trace
from .trace_io import load_trace_json as read_json
from .trace_io import stat_key as _stat_key

logger = logging.getLogger(__name__)

PARSER_VERSION = 8
CACHE_TAG = ".pa2"  # cache files: <trace>.pa2.npz and <trace>.pa2.analysis.json (both validated on load)
HOST_MIN_DUR_US = 10.0
HOST_CATS = {
    "python_function": 0,
    "cpu_op": 1,
    "user_annotation": 2,
    "cuda_runtime": 3,
    "cuda_driver": 4,
}
HOST_CAT_NAMES = (
    "python_function",
    "cpu_op",
    "user_annotation",
    "cuda_runtime",
    "cuda_driver",
)
GPU_KINDS = {"kernel": 0, "gpu_memcpy": 1, "gpu_memset": 2}


class Table:
    """String interning table."""

    def __init__(self, items: list[str] | None = None) -> None:
        self.items: list[str] = list(items or [])
        self.index: dict[str, int] = {
            name: index for index, name in enumerate(self.items)
        }

    def id(self, name: str) -> int:
        index = self.index.get(name)
        if index is None:
            index = len(self.items)
            self.index[name] = index
            self.items.append(name)
        return index


def _validate_event(event, index):
    if not isinstance(event, dict):
        raise ValueError(f"event {index} must be an object")
    label = f"event {index}"
    if not isinstance(event.get("cat", ""), str) or not isinstance(
        event.get("name", ""), str
    ):
        raise ValueError(f"{label} requires string category and name")
    if event.get("ph") in ("s", "t", "f"):
        for key in ("pid", "tid", "id", "scope"):
            if key in event and type(event[key]) not in (int, str):
                raise ValueError(f"{label} invalid flow {key}")
    if event.get("ph") != "X":
        return
    duration_bounds(event, label)
    args = event.get("args")
    if args is not None:
        required_mapping(args, label + " args")
    if event.get("cat") in GPU_KINDS:
        for key in ("pid", "tid"):
            if key in event and type(event[key]) not in (int, str):
                raise ValueError(f"{label} invalid {key}")
        for key in ("stream", "device"):
            if args and key in args:
                nonnegative_integer(args[key], label + " " + key)


def _validate_steps(steps):
    seen = set()
    last_end = None
    for step in steps:
        if (
            step["dur"] <= 0
            or step["name"] in seen
            or (last_end is not None and step["ts"] < last_end)
        ):
            raise ValueError(
                f"Empty, duplicate or overlapping ProfilerStep: {step['name']}"
            )
        seen.add(step["name"])
        last_end = step["ts"] + step["dur"]


def _num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError, OverflowError):
        return default


def extract(data, path=""):
    """Turn a loaded trace dict into (meta, arrays)."""
    return extract_events(require_trace_events(data), data, path)


def _top_meta(meta, data, devices):
    # Identify the same device for activity, memory and hardware ceilings.
    if devices.size:
        ids, counts = np.unique(devices, return_counts=True)
        device = int(ids[np.argmax(counts)])
    else:
        device = 0
    meta["primary_device"] = device
    dev_props = data.get("deviceProperties", [])
    if not isinstance(dev_props, list) or any(
        not isinstance(d, dict) for d in dev_props
    ):
        raise ValueError("Invalid deviceProperties")
    by_id = {}
    for prop in dev_props:
        if "id" in prop:
            key = nonnegative_integer(prop["id"], "deviceProperties.id")
            if key in by_id:
                raise ValueError("Duplicate deviceProperties.id")
            by_id[key] = prop
        if "totalGlobalMem" in prop:
            nonnegative_integer(prop["totalGlobalMem"], "totalGlobalMem")
    selected = by_id.get(device, {})
    if not by_id and len(dev_props) == 1 and device == 0:
        selected = dev_props[0]
    meta["device"] = {
        "name": selected.get("name"),
        "total_mem": selected.get("totalGlobalMem"),
        "num_sms": selected.get("numSms"),
        "n_visible": len(dev_props),
    }
    meta["device_props"] = [
        {"id": d.get("id"), "name": d.get("name"), "total_mem": d.get("totalGlobalMem")}
        for d in dev_props
    ]
    di = required_mapping(data.get("distributedInfo", {}), "distributedInfo")
    if "rank" in di:
        nonnegative_integer(di["rank"], "rank")
    if "world_size" in di:
        world = nonnegative_integer(di["world_size"], "world_size", positive=True)
        if di.get("rank", 0) >= world:
            raise ValueError("rank must be smaller than world_size")
    meta["dist"] = {
        k: di.get(k)
        for k in ("backend", "rank", "world_size", "pg_count", "nccl_version")
    }
    pgs = []
    for pg in di.get("pg_config") or []:
        try:
            pgs.append(
                {
                    "name": str(pg.get("pg_name")),
                    "desc": pg.get("pg_desc"),
                    "size": pg.get("pg_size"),
                    "ranks": pg.get("ranks") or [],
                    "backend": pg.get("backend_config"),
                }
            )
        except (AttributeError, TypeError) as error:
            raise ValueError("invalid process-group metadata") from error
    meta["pg_config"] = pgs
    meta["flags"] = {
        k: data.get(k)
        for k in ("with_stack", "profile_memory", "record_shapes", "with_flops")
    }
    meta["base_time_ns"] = data.get("baseTimeNanoseconds")
    meta["cuda_runtime_version"] = data.get("cuda_runtime_version")


def extract_events(events, data, path=""):
    """Single pass over an event iterable; `data` holds the top-level keys (filled by the time events end)."""
    meta = {"parser_version": PARSER_VERSION, "path": path}

    kn = Table()  # gpu activity names
    hn = Table()  # host frame names
    colls, descs, pgnames, dtypes, rankstrs = (
        Table(),
        Table(),
        Table(),
        Table(),
        Table(),
    )
    counts = {}
    steps, threads = [], {}

    g_ts, g_dur, g_stream, g_kind, g_name, g_dev, g_bytes, g_corr, g_ext = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    c_idx, c_coll, c_desc, c_pg, c_in, c_out, c_dt, c_gs, c_rk = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    h_ts, h_dur, h_tid, h_name, h_cat = [], [], [], [], []
    l_ts, l_dur, l_tid = [], [], []
    a_ts, a_dur, a_tid, a_name = [], [], [], []
    r_corr, r_ts, r_tid = [], [], []
    m_ts, m_alloc, m_resv, m_dev = [], [], [], []
    # record_param_comms host ops (message sizes and peers; coalesced p2p kernels carry neither)
    p_ts, p_dur, p_tid, p_coll, p_desc, p_pg, p_in, p_out, p_dt, p_gs, p_peer = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    flops_by_ext = {}
    launch_names = {}
    hmin = HOST_MIN_DUR_US
    host_cats = HOST_CATS

    for index, e in enumerate(events):
        _validate_event(e, index)
        cat = e.get("cat")
        counts[cat] = counts.get(cat, 0) + 1
        if cat == "python_function" and e.get("ph") == "X":
            d = e.get("dur", 0)
            if d is not None and d >= hmin:
                h_ts.append(e.get("ts", 0.0))
                h_dur.append(d)
                h_tid.append(e.get("tid", -1))
                h_name.append(hn.id(e.get("name", "?")))
                h_cat.append(0)
            continue
        if cat == "ac2g" or cat == "fwdbwd":
            continue
        ph = e.get("ph")
        if cat == "cuda_runtime" or cat == "cuda_driver":
            if ph != "X":
                continue
            name = e.get("name", "?")
            d = e.get("dur", 0) or 0
            ts = e.get("ts", 0.0)
            tid = e.get("tid", -1)
            args = e.get("args") or {}
            corr = args.get("correlation")
            if corr is not None:
                r_corr.append(corr)
                r_ts.append(ts)
                r_tid.append(tid)
            ln = launch_names.get(name)
            if ln is None:
                ln = (taxonomy.is_launch_api(name), taxonomy.is_alloc_api(name))
                launch_names[name] = ln
            if ln[0]:
                l_ts.append(ts)
                l_dur.append(d)
                l_tid.append(tid)
            if ln[1]:
                a_ts.append(ts)
                a_dur.append(d)
                a_tid.append(tid)
                a_name.append(hn.id(name))
            if d >= hmin:
                h_ts.append(ts)
                h_dur.append(d)
                h_tid.append(tid)
                h_name.append(hn.id(name))
                h_cat.append(host_cats[cat])
            continue
        if cat == "cpu_op" or cat == "user_annotation":
            if ph != "X":
                continue
            name = e.get("name", "?")
            d = e.get("dur", 0) or 0
            if cat == "cpu_op":
                args = e.get("args")
                if args and "flops" in args:
                    ext = args.get("External id")
                    if ext is not None:
                        flops_by_ext[ext] = (
                            _num(args["flops"], np.nan)
                            if ext not in flops_by_ext
                            else np.nan
                        )
                if name == "record_param_comms" and args:
                    cn = args.get("Collective name")
                    p_ts.append(e.get("ts", 0.0))
                    p_dur.append(d)
                    p_tid.append(e.get("tid", -1))
                    p_coll.append(colls.id(cn) if cn is not None else -1)
                    ds = args.get("Process Group Description")
                    p_desc.append(descs.id(ds) if ds is not None else -1)
                    pn = args.get("Process Group Name")
                    p_pg.append(pgnames.id(str(pn)) if pn is not None else -1)
                    p_in.append(_num(args.get("In msg nelems"), np.nan))
                    p_out.append(_num(args.get("Out msg nelems"), np.nan))
                    dt = args.get("dtype")
                    p_dt.append(dtypes.id(dt) if dt is not None else -1)
                    p_gs.append(int(_num(args.get("Group size"), 0)))
                    peer = args.get("Src Rank" if cn == "recv" else "Dst Rank")
                    if isinstance(peer, str) and peer.isdecimal():
                        peer = int(peer)
                    p_peer.append(peer if type(peer) is int and peer >= 0 else -1)
            else:
                if name.startswith("ProfilerStep#"):
                    steps.append(
                        {
                            "name": name,
                            "ts": e.get("ts", 0.0),
                            "dur": d,
                            "tid": e.get("tid"),
                        }
                    )
            if d >= hmin or cat == "user_annotation":
                h_ts.append(e.get("ts", 0.0))
                h_dur.append(d)
                h_tid.append(e.get("tid", -1))
                h_name.append(hn.id(name))
                h_cat.append(host_cats[cat])
            continue
        kind = GPU_KINDS.get(cat)
        if kind is not None:
            if ph != "X":
                continue
            args = e.get("args") or {}
            name = e.get("name", "?")
            idx = len(g_ts)
            g_ts.append(e.get("ts", 0.0))
            g_dur.append(e["dur"])
            g_stream.append(args.get("stream", e.get("tid", -1)))
            g_kind.append(kind)
            g_name.append(kn.id(name))
            g_dev.append(args.get("device", 0))
            g_corr.append(args.get("correlation", -1))
            g_ext.append(args.get("External id", -1))
            if kind == 0:
                g_bytes.append(0.0)
                nl = name.lower()
                if "nccl" in nl or "deep_ep" in nl:
                    c_idx.append(idx)
                    cn = args.get("Collective name")
                    c_coll.append(colls.id(cn) if cn is not None else -1)
                    ds = args.get("Process Group Description")
                    c_desc.append(descs.id(ds) if ds is not None else -1)
                    pn = args.get("Process Group Name")
                    c_pg.append(pgnames.id(str(pn)) if pn is not None else -1)
                    c_in.append(_num(args.get("In msg nelems"), np.nan))
                    c_out.append(_num(args.get("Out msg nelems"), np.nan))
                    dt = args.get("dtype")
                    c_dt.append(dtypes.id(dt) if dt is not None else -1)
                    c_gs.append(int(_num(args.get("Group size"), 0)))
                    rk = args.get("Process Group Ranks")
                    c_rk.append(rankstrs.id(str(rk)) if rk is not None else -1)
            else:
                g_bytes.append(_num(args.get("bytes"), 0.0))
            continue
        if cat == "cpu_instant_event":
            if e.get("name") == "[memory]":
                label = f"memory event {index}"
                args = required_mapping(e.get("args"), label + " args")
                if args.get("Device Type") == 1:
                    if type(args["Device Type"]) is not int:
                        raise ValueError(f"{label} invalid Device Type")
                    m_ts.append(finite_value(e.get("ts"), label + " ts"))
                    for column, key in (
                        (m_alloc, "Total Allocated"),
                        (m_resv, "Total Reserved"),
                        (m_dev, "Device Id"),
                    ):
                        column.append(
                            nonnegative_integer(args.get(key), f"{label} {key}")
                        )
            continue
        if ph == "M":
            if e.get("name") == "thread_name":
                a = e.get("args") or {}
                threads[str(e.get("pid")) + ":" + str(e.get("tid"))] = a.get("name")
            continue

    # Streaming traces may carry the marker after the last event.
    reject_display_copy(data)
    meta["display_copy"] = False
    meta["counts"] = {str(k): v for k, v in counts.items()}
    meta["steps"] = sorted(steps, key=lambda s: s["ts"])
    _validate_steps(meta["steps"])
    meta["threads"] = threads
    meta["kernel_names"] = kn.items
    meta["host_names"] = hn.items
    meta["coll_names"] = colls.items
    meta["pg_descs"] = descs.items
    meta["pg_names"] = pgnames.items
    meta["dtypes"] = dtypes.items
    meta["rank_strs"] = rankstrs.items
    meta["flops_ops"] = len(flops_by_ext)

    f8, i8 = np.float64, np.int64
    arr = {
        "g_ts": np.array(g_ts, f8),
        "g_dur": np.array(g_dur, f8),
        "g_stream": np.array(g_stream, i8),
        "g_kind": np.array(g_kind, np.int8),
        "g_name": np.array(g_name, np.int32),
        "g_dev": np.array(g_dev, i8),
        "g_bytes": np.array(g_bytes, f8),
        "c_idx": np.array(c_idx, i8),
        "c_coll": np.array(c_coll, np.int32),
        "c_desc": np.array(c_desc, np.int32),
        "c_pg": np.array(c_pg, np.int32),
        "c_in": np.array(c_in, f8),
        "c_out": np.array(c_out, f8),
        "c_dt": np.array(c_dt, np.int32),
        "c_gs": np.array(c_gs, np.int32),
        "c_rk": np.array(c_rk, np.int32),
        "h_ts": np.array(h_ts, f8),
        "h_dur": np.array(h_dur, f8),
        "h_tid": np.array(h_tid, i8),
        "h_name": np.array(h_name, np.int32),
        "h_cat": np.array(h_cat, np.int8),
        "l_ts": np.array(l_ts, f8),
        "l_dur": np.array(l_dur, f8),
        "l_tid": np.array(l_tid, i8),
        "a_ts": np.array(a_ts, f8),
        "a_dur": np.array(a_dur, f8),
        "a_tid": np.array(a_tid, i8),
        "a_name": np.array(a_name, np.int32),
        "m_ts": np.array(m_ts, f8),
        "m_alloc": np.array(m_alloc, f8),
        "m_resv": np.array(m_resv, f8),
        "m_dev": np.array(m_dev, i8),
        "p_ts": np.array(p_ts, f8),
        "p_dur": np.array(p_dur, f8),
        "p_tid": np.array(p_tid, i8),
        "p_coll": np.array(p_coll, np.int32),
        "p_desc": np.array(p_desc, np.int32),
        "p_pg": np.array(p_pg, np.int32),
        "p_in": np.array(p_in, f8),
        "p_out": np.array(p_out, f8),
        "p_dt": np.array(p_dt, np.int32),
        "p_gs": np.array(p_gs, np.int32),
        "p_peer": np.array(p_peer, i8),
    }
    _top_meta(meta, data if isinstance(data, dict) else {}, arr["g_dev"])
    # Launch site (host ts/tid) of each GPU activity, via the CUPTI correlation id.
    g_corr = np.array(g_corr, i8)
    n = g_corr.size
    launch_ts = np.full(n, np.nan)
    launch_tid = np.full(n, -1, dtype=i8)
    if r_corr and n:
        rc = np.array(r_corr, i8)
        order = np.argsort(rc, kind="mergesort")
        rc = rc[order]
        rts = np.array(r_ts, f8)[order]
        rtid = np.array(r_tid, i8)[order]
        pos = np.searchsorted(rc, g_corr)
        pos = np.clip(pos, 0, rc.size - 1)
        # A reused correlation or a later API cannot prove a launch site.
        hit = (g_corr >= 0) & (rc[pos] == g_corr) & (rts[pos] <= arr["g_ts"])
        hit &= np.searchsorted(rc, g_corr, side="right") == pos + 1
        launch_ts[hit] = rts[pos[hit]]
        launch_tid[hit] = rtid[pos[hit]]
    arr["g_launch_ts"] = launch_ts
    arr["g_launch_tid"] = launch_tid
    g_flops = np.full(n, np.nan)
    if flops_by_ext and n:
        ext = np.array(g_ext, i8)
        # CPU operator work has no unambiguous split across multiple kernels.
        indices = np.flatnonzero((arr["g_kind"] == 0) & (ext >= 0))
        ids, first, counts = np.unique(
            ext[indices], return_index=True, return_counts=True
        )
        for key, index in zip(
            ids[counts == 1], indices[first[counts == 1]], strict=True
        ):
            work = flops_by_ext.get(int(key))
            if work is not None and np.isfinite(work) and work > 0:
                g_flops[index] = work
    arr["g_flops"] = g_flops
    return meta, arr


def cache_paths(path: str, suffix: str, cache_dir: str | None = None) -> list[str]:
    digest = hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:12]
    filename = f"{digest}.{os.path.basename(path)}{suffix}"
    if cache_dir:
        return [os.path.join(cache_dir, filename)]
    fallback = os.path.expanduser("~/.cache/profile_analyzer")
    return [os.fspath(path) + suffix, os.path.join(fallback, filename)]


@contextmanager
def atomic_cache_file(target, *, binary=False):
    """Publish a complete cache only after the writer closes successfully."""
    directory = os.path.dirname(target) or "."
    os.makedirs(directory, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            dir=directory,
            mode="wb" if binary else "w",
            encoding=None if binary else "utf-8",
            delete=False,
        ) as output:
            temporary_path = output.name
            yield output
        os.replace(temporary_path, target)
    finally:
        if temporary_path is not None:
            with suppress(FileNotFoundError):
                os.unlink(temporary_path)


def _array_checksum(metadata, arrays):
    """Detect incomplete or mixed cache columns without copying array payloads."""
    digest = hashlib.sha256(metadata.encode("utf-8"))
    for name, column in sorted(arrays.items()):
        if column.ndim != 1 or column.dtype.kind not in ("f", "i", "u"):
            raise ValueError(f"Unexpected cached column {name}")
        digest.update(json.dumps([name, column.dtype.str, column.size]).encode())
        digest.update(column)
    return digest.hexdigest()


def save_npz(path, meta, arr, cache_dir=None):
    metadata = json.dumps(meta, allow_nan=False)
    checksum = _array_checksum(metadata, arr)
    for target in cache_paths(path, CACHE_TAG + ".npz", cache_dir):
        try:
            with atomic_cache_file(target, binary=True) as output:
                np.savez_compressed(
                    output, meta=np.array(metadata), checksum=np.array(checksum), **arr
                )
            return target
        except OSError as error:
            logger.debug(f"Cannot write parse cache {target}: {error}")
    return None


def load_npz(path, cache_dir=None):
    for target in cache_paths(path, CACHE_TAG + ".npz", cache_dir):
        try:
            with np.load(target, allow_pickle=False) as archive:
                if len(set(archive.files)) != len(archive.files):
                    continue
                metadata = str(archive["meta"])
                meta = strict_decoder().decode(metadata)
                if not isinstance(meta, dict):
                    continue
                if meta.get("parser_version") != PARSER_VERSION or meta.get(
                    "source_stat"
                ) != _stat_key(path):
                    continue
                arrays = {
                    name: archive[name]
                    for name in archive.files
                    if name not in ("meta", "checksum")
                }
                if str(archive["checksum"]) != _array_checksum(metadata, arrays):
                    continue
                if meta["source_stat"] == _stat_key(path):
                    return meta, arrays
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            EOFError,
            BadZipFile,
            zlib.error,
        ) as error:
            logger.debug(f"Ignoring unusable parse cache {target}: {error}")
    return None


def load_rank(path, use_cache=True, cache_dir=None, stream=True):
    """Read one rank, checking the same JSON contract in both modes."""
    if use_cache:
        hit = load_npz(path, cache_dir)
        if hit is not None:
            hit[0]["path"] = path
            return hit[0], hit[1], True
    before = _stat_key(path)
    if not stream:
        data = read_json(path)
        meta, arr = extract(data, path)
        del data
        meta["reader"] = "json (whole file)"
    else:
        top = {}
        meta, arr = extract_events(iter_trace(path, top), top, path)
        meta["reader"] = "json (streamed)"
    meta["path"] = path
    if before != _stat_key(path):
        raise ValueError("Trace changed while parsing")
    meta["source_stat"] = before
    if use_cache:
        meta["cache_file"] = save_npz(path, meta, arr, cache_dir)
    return meta, arr, False


_RANK_RE = re.compile(r"rank[_-]?(\d+)", re.IGNORECASE)


def rank_from_filename(path: str) -> int | None:
    m = _RANK_RE.search(os.path.basename(path))
    if m:
        return int(m.group(1))
    m = re.search(r"TP-(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else None
