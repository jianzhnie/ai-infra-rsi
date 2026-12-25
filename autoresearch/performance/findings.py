"""Backend-neutral findings and collective timing helpers for offline artifacts."""

from autoresearch.common.stats import occupied_duration
from autoresearch.common.validation import (
    finite_number,
    nonnegative_integer,
    required_text,
)

FINDING_FIELDS = {
    "phase",
    "rank",
    "shape",
    "duration_us",
    "critical_path",
    "source_artifact",
    "confidence",
    "hypothesis",
    "next_skill",
}
COLLECTIVE_FIELDS = {"collective", "rank", "start_us", "duration_us"}


def validate_findings(value: dict) -> dict:
    if (
        not isinstance(value, dict)
        or type(value.get("version")) is not int
        or value["version"] != 1
    ):
        raise ValueError("Expected findings version 1")
    if set(value) != {"version", "findings"} or not isinstance(value["findings"], list):
        raise ValueError("Findings report requires version and findings")
    for index, finding in enumerate(value["findings"]):
        if not isinstance(finding, dict) or set(finding) != FINDING_FIELDS:
            raise ValueError(f"Finding {index} has invalid fields")
        for field in ("phase", "shape", "source_artifact", "hypothesis"):
            required_text(finding[field], f"Finding {index} {field}")
        nonnegative_integer(finding["rank"], f"Finding {index} rank")
        finite_number(
            finding["duration_us"], f"Finding {index} duration_us", allow_zero=True
        )
        if type(finding["critical_path"]) is not bool:
            raise ValueError(f"Finding {index} critical_path must be boolean")
        if finding["confidence"] not in ("high", "medium", "low", "unknown"):
            raise ValueError(f"Finding {index} has invalid confidence")
        next_skill = finding["next_skill"]
        if next_skill is not None:
            required_text(next_skill, f"Finding {index} next_skill")
    return value


def analyze_collective_intervals(events: list[dict]) -> dict:
    if not isinstance(events, list) or len(events) < 2:
        raise ValueError("Collective analysis requires at least two rank events")
    normalized = []
    collectives = set()
    for event in events:
        if not isinstance(event, dict) or set(event) != COLLECTIVE_FIELDS:
            raise ValueError("Collective event has missing or unknown fields")
        required_text(event["collective"], "Collective name")
        nonnegative_integer(event["rank"], "Collective rank")
        start = finite_number(event["start_us"], "Collective start_us", allow_zero=True)
        duration = finite_number(event["duration_us"], "Collective duration_us")
        collectives.add(event["collective"])
        normalized.append((event["rank"], start, start + duration))
    if len(collectives) != 1:
        raise ValueError("One analysis requires exactly one collective instance")
    ranks = [event[0] for event in normalized]
    if len(set(ranks)) != len(ranks):
        raise ValueError("Each rank must have exactly one event")
    first_start = min(event[1] for event in normalized)
    last_start = max(event[1] for event in normalized)
    first_end = min(event[2] for event in normalized)
    intervals = [[start, end] for _rank, start, end in normalized]
    return {
        "collective": collectives.pop(),
        "rank_count": len(ranks),
        "arrival_skew_us": last_start - first_start,
        "occupied_union_us": occupied_duration(intervals),
        "fully_overlapped_us": max(0.0, first_end - last_start),
        "slowest_arrival_rank": max(normalized, key=lambda event: event[1])[0],
        "earliest_finish_rank": min(normalized, key=lambda event: event[2])[0],
        "rank_events": [
            {"rank": rank, "start_us": start, "end_us": end}
            for rank, start, end in sorted(normalized)
        ],
    }


def aligned_rank_times(durations_us: dict[int, float], world_size: int) -> dict:
    """Use local durations of one synchronized step, never absolute rank clocks."""
    nonnegative_integer(world_size, "world_size", positive=True)
    if not isinstance(durations_us, dict) or len(durations_us) != world_size:
        raise ValueError("Expected one duration per rank")
    for rank, value in durations_us.items():
        if nonnegative_integer(rank, "rank") >= world_size:
            raise ValueError("rank outside world_size")
        finite_number(value, "rank duration")
    wall = max(durations_us.values())
    return {
        "wall_us": wall,
        "slowest_ranks": sorted(r for r, t in durations_us.items() if t == wall),
        "rank_spread_us": wall - min(durations_us.values()),
    }
