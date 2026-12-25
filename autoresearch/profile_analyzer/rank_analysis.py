# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank parsing, caching, parallel analysis and report dispatch."""

import hashlib
import json
import logging
import multiprocessing as mp
import os
import resource
import sys
import time
import traceback
from pathlib import Path

from autoresearch.common.json_io import read_json
from autoresearch.profile_analyzer import (
    decompose,
    intervals,
    legacy_metrics,
    memory,
    parse,
    pipeline,
    report,
    run_metrics,
    trace_io,
)

from .json_report import SCHEMA as SCHEMA
from .json_report import compact_rank as compact_rank
from .json_report import dump_json as dump_json
from .json_report import dumps as dumps
from .json_report import jsonable as _jsonable
from .json_report import run_json as run_json

ANALYSIS_SUFFIX = parse.CACHE_TAG + ".analysis.json"
# peak RSS per worker ~ this many times the compressed trace size (measured: stdlib json streamed 0.4 GiB for a
# 150 MB trace; whole-file readers, ~90x)
RSS_PER_GZ_BYTE_STREAM = 5
RSS_PER_GZ_BYTE_WHOLE = 90


logger = logging.getLogger(__name__)


def _opts_key(opts):
    keep = {
        k: opts.get(k)
        for k in ("gpus_per_node", "nvlink_gbps", "net_gbps", "peak_tflops", "step")
    }
    # Analysis truncates detail before caching. A larger request must see all its rows.
    keep["top_n"] = max(decompose.MIN_TOP_KERNELS, int(opts.get("top_n", 20)))
    keep["gap_limit"] = opts.get("gap_limit", decompose.TOP_GAPS_KEPT)
    return hashlib.sha1(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:10]


def _analysis_key(path, opts):
    return {
        "parser": parse.PARSER_VERSION,
        "analysis": decompose.ANALYSIS_VERSION,
        "opts": _opts_key(opts),
        "source_stat": parse._stat_key(path),
        # A trace without distributedInfo inherits rank from its filename.
        "filename_rank": parse.rank_from_filename(path),
    }


def _analysis_checksum(result):
    # Keep the writer's order: report keys can be both integers and strings.
    encoded = json.dumps(result, default=_jsonable, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_cached_analysis(path, opts):
    if opts.get("no_cache"):
        return None
    key = _analysis_key(path, opts)
    for c in parse.cache_paths(path, ANALYSIS_SUFFIX, opts.get("cache_dir")):
        try:
            d = read_json(Path(c))
            if not isinstance(d, dict) or d.get("_key") != key:
                continue
            checksum = d.pop("_checksum", None)
            if checksum != _analysis_checksum(d) or key[
                "source_stat"
            ] != parse._stat_key(path):
                continue
            d["cache"]["analysis_from_cache"] = True
            d["path"] = path
            return d
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.debug(f"Ignoring unusable analysis cache {c}: {error}")
            continue
    return None


def save_analysis(path, res, opts, *, source_stat=None):
    if opts.get("no_cache"):
        return
    key = _analysis_key(path, opts)
    if source_stat is not None and key["source_stat"] != source_stat:
        raise ValueError("Trace changed during analysis")
    res["_key"] = key
    for target in parse.cache_paths(path, ANALYSIS_SUFFIX, opts.get("cache_dir")):
        try:
            with parse.atomic_cache_file(target) as output:
                payload = {**res, "_checksum": _analysis_checksum(res)}
                json.dump(payload, output, default=_jsonable, allow_nan=False)
            return
        except (OSError, ValueError, TypeError) as error:
            logger.debug(f"Cannot write analysis cache {target}: {error}")


def build_rank_result(r, opts):
    meta = r.meta
    wins = r.windows()
    res = {
        "path": meta.get("path"),
        "rank": r.rank,
        "coords": pipeline.coords(meta),
        "device": meta.get("device"),
        "flags": meta.get("flags"),
        "event_counts": meta.get("counts"),
        "flops_ops": meta.get("flops_ops", 0),
        "driver_threads": r.driver_tids,
        "other_device_events": r.other_device_events,
        "thread_names": {
            k.split(":")[1]: v for k, v in (meta.get("threads") or {}).items()
        },
        "base_time_ns": meta.get("base_time_ns"),
        "windows": [{k: w[k] for k in ("step", "t0", "t1", "source")} for w in wins],
    }
    if res["coords"].get("rank") is None:
        res["coords"]["rank"] = parse.rank_from_filename(meta.get("path") or "")
        res["rank"] = res["coords"]["rank"]
    inf = {}
    for x in r.comm["inferred"]:
        if x:
            inf[x] = inf.get(x, 0) + 1
    res["comm_meta"] = {
        "n": int(r.a["c_idx"].size),
        "no_pg": int(sum(1 for x in r.comm["inferred"] if x and x != "deepep-kernel")),
        "inferred": inf,
    }
    res["reader"] = meta.get("reader")
    if not wins:
        raise ValueError("no GPU activity and no ProfilerStep annotation")
    want = opts.get("step")
    prim = None
    if want is not None:
        for w in wins:
            if w["step"].endswith(f"#{want}"):
                prim = w
    if want is not None and prim is None:
        available = ", ".join(w["step"] for w in wins)
        raise ValueError(f"ProfilerStep {want} not found; available: {available}")
    if prim is None:
        prim = wins[-1]
    res["primary"] = r.analyze_window(prim)
    res["per_step"] = []
    if len(wins) > 1:
        for w in wins:
            rr = res["primary"] if w is prim else r.analyze_window(w)
            res["per_step"].append(
                {
                    "step": w["step"],
                    "wall_us": rr["window"]["wall_us"],
                    "buckets_us": rr["buckets_us"],
                    "conservation": rr["conservation"],
                    "gpu_busy_us": rr["gpu_busy_us"],
                }
            )
    res["v1"] = legacy_metrics.rank_ledger(r, res)
    busy = intervals.union(r.g_start[r.g_sel], r.g_end[r.g_sel])
    covered = intervals.union([w["t0"] for w in wins], [w["t1"] for w in wins])
    res["outside_window_us"] = intervals.total(intervals.subtract(busy, covered))
    return res


def _load_arrays(path, opts):
    return parse.load_rank(
        path,
        use_cache=not opts.get("no_cache"),
        cache_dir=opts.get("cache_dir"),
        stream=opts.get("stream", True),
    )


def analyze_path(args):
    path, opts = args
    t = time.time()
    try:
        hit = load_cached_analysis(path, opts)
        if hit is not None:
            hit["cache"]["seconds"] = time.time() - t
            return hit
        meta, arr, from_cache = _load_arrays(path, opts)
        t_parse = time.time() - t
        r = decompose.Rank(meta, arr, opts)
        res = build_rank_result(r, opts)
        res["path"] = path
        res["cache"] = {
            "parse_from_cache": from_cache,
            "analysis_from_cache": False,
            "parse_s": t_parse,
            "analyze_s": time.time() - t - t_parse,
            "seconds": time.time() - t,
            "cache_file": meta.get("cache_file"),
        }
        save_analysis(path, res, opts, source_stat=meta["source_stat"])
        return res
    except MemoryError:
        return {
            "path": path,
            "rank": parse.rank_from_filename(path),
            "error": "MemoryError while parsing",
        }
    except Exception as e:  # never crash the whole report on one bad trace
        return {
            "path": path,
            "rank": parse.rank_from_filename(path),
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-2000:],
        }


def load_rank_obj(path, opts):
    meta, arr, _ = _load_arrays(path, opts)
    return decompose.Rank(meta, arr, opts)


def find_traces(d):
    if os.path.isfile(d):
        return [d]
    fs = sorted(
        os.path.join(d, f)
        for f in os.listdir(d)
        if trace_io.is_trace_file(f) and os.path.isfile(os.path.join(d, f))
    )
    if not fs:
        for root, _dirs, files in os.walk(d):
            for f in files:
                if trace_io.is_trace_file(f):
                    fs.append(os.path.join(root, f))
        fs.sort()
    return fs


def _mem_available():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def _need_bytes(path, stream=True):
    try:
        gz = os.path.getsize(path)
    except OSError:
        return 0
    if not path.endswith(".gz"):
        gz = gz / 8.0
    k = RSS_PER_GZ_BYTE_WHOLE if not stream else RSS_PER_GZ_BYTE_STREAM
    return int(gz * k + (512 << 20))


def _workers(paths, opts):
    """Parallel parse workers: bounded by cores, by the trace count, and by available RAM."""
    if opts.get("jobs"):
        return max(1, int(opts["jobs"])), None
    n = min(len(paths), os.cpu_count() or 1)
    avail = _mem_available()
    note = None
    if (
        avail
        and not opts.get("stream", True)
        and avail * 0.8 < n * max(_need_bytes(p, stream=False) for p in paths)
    ):
        opts["stream"] = True
    if avail:
        need = max(_need_bytes(p, stream=opts.get("stream", True)) for p in paths)
        fit = int(avail * 0.8 // max(need, 1))
        if fit < n:
            note = f"RAM: {avail / 2**30:.1f} GiB available, ~{need / 2**30:.1f} GiB per trace -> {int(max(fit, 1)):d} worker(s) instead of {int(n):d}"
            if fit < 1:
                note += " (even one may not fit; expect swapping or an OOM kill)"
        n = max(1, min(n, fit))
    return n, note


def load_run(d, opts, only_rank=None):
    paths = find_traces(d)
    if not paths:
        raise SystemExit(f"no trace files (*.pt.trace.json[.gz]) found in {d}")
    if only_rank is not None:
        sel = [p for p in paths if parse.rank_from_filename(p) == only_rank]
        paths = sel or paths
    t = time.time()
    results = {}
    need = []
    for path in paths:
        cached = load_cached_analysis(path, opts)
        if cached is None:
            need.append((path, opts))
        else:
            results[path] = cached
    nw = 0
    rss_self0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if need:
        nw, note = _workers([p for p, _ in need], opts)
        nw = min(nw, len(need))
        logger.info(
            f"analyzing {int(len(need)):d} trace(s) without an analysis cache ({int(len(paths) - len(need)):d} cached) with {int(nw):d} worker(s); a first parse takes ~40-60 s per 150 MB trace"
        )
        if note:
            logger.info(note)
        done = [0]

        def _progress(res):
            done[0] += 1
            c = res.get("cache") or {}
            logger.info(
                f"{int(done[0]):d}/{int(len(need)):d} rank {res.get('rank')!s} {('ERROR' if res.get('error') else 're-analyzed from parse cache' if c.get('parse_from_cache') else 'parsed')!s} in {c.get('seconds', time.time() - t):.1f} s{(': ' + res['error'] if res.get('error') else '')!s}"
            )

        if nw > 1:
            ctx = (
                mp.get_context("fork")
                if "fork" in mp.get_all_start_methods()
                else mp.get_context()
            )
            with ctx.Pool(nw) as pool:
                for res in pool.imap_unordered(analyze_path, need):
                    results[res["path"]] = res
                    _progress(res)
        else:
            for x in need:
                res = analyze_path(x)
                results[res["path"]] = res
                _progress(res)
    ranks = [results[p] for p in paths]
    # dedupe identical global ranks (e.g. a copy of the same trace)
    seen, uniq, dups = set(), [], []
    for r in ranks:
        k = r.get("rank")
        if not r.get("error") and k is not None and k in seen:
            dups.append(r["path"])
            continue
        if not r.get("error"):
            seen.add(k)
        uniq.append(r)
    uniq.sort(
        key=lambda r: (
            r.get("rank") is None,
            r.get("rank") if r.get("rank") is not None else 0,
            bool(r.get("error")),
        )
    )
    if only_rank is not None:
        selected = [r for r in uniq if r.get("rank") == only_rank]
        if not selected:
            profiled = [r.get("rank") for r in uniq]
            raise SystemExit(f"rank {only_rank} not found; profiled ranks: {profiled}")
        uniq = selected
    run = {
        "dir": os.path.abspath(d),
        "ranks": uniq,
        "duplicates_skipped": dups,
        "load_s": time.time() - t,
    }
    parsed = [
        r
        for r in ranks
        if (r.get("cache") or {}).get("analysis_from_cache") is False
        and not (r.get("cache") or {}).get("parse_from_cache")
    ]
    rss = 0
    if nw > 1:
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    elif need:
        rss = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, rss_self0)
    readers = sorted({r.get("reader") for r in parsed if r.get("reader")})
    run["timing"] = {
        "n_traces": len(paths),
        "analysis_cache_hits": len(paths) - len(need),
        "parsed": len(parsed),
        "analyzed": len(need) - len(parsed),
        "workers": max(nw, 1),
        "reader": ", ".join(readers) if readers else None,
        "peak_worker_rss_gib": (
            (rss / 2**30 if sys.platform == "darwin" else rss * 1024.0 / 2**30)
            if rss
            else None
        ),
        "no_cache": bool(opts.get("no_cache")),
    }
    run["coverage"] = run_metrics.coverage(run)
    comparable = [] if run["coverage"].get("aggregate_blocked") else uniq
    run["pipeline"] = pipeline.pipeline_view(comparable)
    run["contrasts"] = pipeline.contrasts(comparable)
    run["memory_mgmt"] = memory.stage_view(comparable)
    return run


def run(sub, a, opts):
    if sub == "diff":
        ra = load_run(a.RUN_A, opts)
        rb = load_run(a.RUN_B, opts)
        if a.json:
            print(
                dumps(
                    {
                        "schema": SCHEMA,
                        "A": run_json(ra, a.json_full),
                        "B": run_json(rb, a.json_full),
                    },
                )
            )
        else:
            print(report.diff_text(ra, rb))
        return 0
    only = a.rank if sub == "overview" else None
    if sub in ("rank", "gaps", "phases", "memory", "stack"):
        only = a.R
    if sub == "gaps" and a.top > decompose.TOP_GAPS_KEPT:
        opts = {**opts, "gap_limit": a.top}
    t_start = time.time()
    run = load_run(a.profile_dir, opts, only_rank=only)
    if sub == "overview":
        run["timing"]["seconds"] = time.time() - t_start
        if a.json:
            print(dump_json(run_json(run, full=a.json_full, quick=a.quick)))
        else:
            print(report.overview(run, quick=a.quick))
        return 0
    if sub == "ranks":
        print(
            dumps(
                [
                    {k: r.get(k) for k in ("rank", "path", "coords", "error")}
                    for r in run["ranks"]
                ],
            )
            if a.json
            else report.ranks_table(run)
        )
        return 0
    if sub == "comm":
        print(
            dumps(run_metrics.comm_by_dim(run))
            if a.json
            else report.comm_text(run, a.dim)
        )
        return 0
    if sub == "kernels":
        print(report.kernels_text(run, a.cls, a.rank, a.top_n))
        return 0
    r = _pick(run, a.R)
    if r.get("error") and sub != "rank":
        raise SystemExit(f"rank {a.R}: {r['error']} ({r['path']})")
    if sub == "rank":
        print(dumps(r) if a.json else report.rank_detail(r, a.top_n))
    elif sub == "phases":
        print(dumps(r["primary"]["phases"]) if a.json else report.phases_text(r))
    elif sub == "gaps":
        print(
            dumps(r["primary"]["gaps_top"][: a.top])
            if a.json
            else report.gaps_text(r, a.top)
        )
    elif sub == "memory":
        ro = load_rank_obj(r["path"], opts)
        w = r["primary"]["window"]
        tl = memory.timeline(ro, w["t0"], w["t1"], a.bins)
        print(
            dumps({"summary": r["primary"]["memory"], "timeline": tl})
            if a.json
            else report.memory_text(r, tl)
        )
    elif sub == "stack":
        ro = load_rank_obj(r["path"], opts)
        print(report.stack_text(r, ro, a.t0, a.t1))
    return 0


def _pick(run, R):
    for r in run["ranks"]:
        if r.get("rank") == R:
            return r
    raise SystemExit(
        f"rank {R} not found; profiled ranks: {[r.get('rank') for r in run['ranks']]}"
    )
