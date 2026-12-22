"""All-to-all split plans, SHMEM protocol and routing conservation."""

from collections import Counter
from itertools import accumulate

from autoresearch.common.validation import required_text

from .inputs import count


def transpose(send):
    if (
        not isinstance(send, list)
        or not send
        or any(not isinstance(row, list) or len(row) != len(send) for row in send)
    ):
        raise ValueError("expected square matrix")
    return [[count(v, True) for v in row] for row in zip(*send, strict=True)]


def exchange_plan(send, hidden, nodes=1):
    """Compute counts and offsets without dispatching a device workload."""
    count(hidden)
    recv = transpose(send)
    if len(send) % count(nodes):
        raise ValueError("nodes must evenly partition the rank matrix")
    local_size = len(send) // nodes
    remote_rows = sum(
        rows
        for src, row in enumerate(send)
        for dst, rows in enumerate(row)
        if src // local_size != dst // local_size
    )
    if nodes > 1 and not remote_rows:
        raise ValueError("no cross-node traffic in send matrix")
    sent = [[v * hidden for v in row] for row in send]
    counts = [[v * hidden for v in row] for row in recv]
    return {
        "mode": "plan",
        "nodes": nodes,
        "cross_node_rows": remote_rows,
        "send": send,
        "hidden": hidden,
        "send_elements": sent,
        "send_offsets": [list(accumulate(row[:-1], initial=0)) for row in sent],
        "recv": recv,
        "recv_elements": counts,
        "offsets": [list(accumulate(row[:-1], initial=0)) for row in counts],
    }


def protocol(mode, events):
    order = {
        "push": "write visible notify consume ack reuse",
        "pull": "write notify read_done ack reuse",
    }[mode].split()
    state = {}
    for i, row in enumerate(events):
        key = required_text(row["buffer"], "buffer")
        gen, idx = state.get(key, (0, 0))
        if count(row["generation"], True) != gen or row["event"] != order[idx]:
            return {"status": "failed", "position": i, "expected": [gen, order[idx]]}
        state[key] = (gen + 1, 0) if idx + 1 == len(order) else (gen, idx + 1)
    return {
        "status": "passed"
        if state and all(idx == 0 for _, idx in state.values())
        else "failed",
        "buffers": len(state),
    }


def distributed(send, recv, expected, actual):
    planned = transpose(send)
    transpose(recv)
    if (
        len(recv) != len(send)
        or not isinstance(expected, list)
        or not isinstance(actual, list)
        or len(expected) != len(send)
        or len(actual) != len(send)
    ):
        raise ValueError("rank count mismatch")

    def slots(row):
        if not isinstance(row, list):
            raise ValueError("expected slot list")
        return Counter(required_text(s, "slot") for s in row)

    mismatches = [
        {"src": src, "dst": dst, "expected": value, "actual": recv[dst][src]}
        for dst, row in enumerate(planned)
        for src, value in enumerate(row)
        if value != recv[dst][src]
    ]
    differences = []
    for rank, (a, b) in enumerate(zip(expected, actual, strict=True)):
        want, got = slots(a), slots(b)
        if want != got:
            differences.append(
                {"rank": rank, "missing": dict(want - got), "extra": dict(got - want)}
            )
    return {
        "status": "failed" if mismatches or differences else "passed",
        "bad_ranks": [item["rank"] for item in differences],
        "counts_match": not mismatches,
        "count_mismatches": mismatches,
        "slot_mismatches": differences,
    }
