"""Small synthetic rank traces and pinned inputs shared by profiler tests."""

import hashlib
import json


def profiler_step(step, ts, dur):
    return {
        "ph": "X",
        "cat": "user_annotation",
        "name": f"ProfilerStep#{step}",
        "ts": ts,
        "dur": dur,
        "tid": 1,
        "pid": 99,
    }


def gpu_slice(ts, dur, stream=7, name="matmul", **args):
    return {
        "ph": "X",
        "cat": "kernel",
        "name": name,
        "ts": ts,
        "dur": dur,
        "pid": 0,
        "tid": stream,
        "args": {"stream": stream, "device": 0, **args},
    }


def write_rank(path, events, rank=0, world=1):
    path.write_text(
        json.dumps(
            {
                "distributedInfo": {"rank": rank, "world_size": world},
                "traceEvents": events,
            }
        )
    )


def flow(kind, stream, ts, identifier=42):
    return {
        "ph": kind,
        "cat": "dependency",
        "pid": 0,
        "tid": stream,
        "id": identifier,
        "ts": ts,
    }


def manifest_for(tmp_path, ranks, steps=(5,)):
    traces = []
    for rank, events in enumerate(ranks):
        path = tmp_path / f"rank{rank}.pt.trace.json"
        write_rank(path, events, rank, len(ranks))
        traces.append(
            {
                "path": path.name,
                "rank": rank,
                "artifact_id": f"trace-{rank}",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return {
        "version": 1,
        "time_unit": "us",
        "steps": list(steps),
        "world_size": len(ranks),
        "traces": traces,
    }


def two_streams():
    return [
        profiler_step(5, 0, 100),
        gpu_slice(0, 30, 7),
        gpu_slice(30, 10, 7),
        gpu_slice(0, 20, 8),
        gpu_slice(50, 40, 8, "ncclDevKernel_AllReduce"),
        flow("s", 7, 40),
        flow("f", 8, 50),
    ]
