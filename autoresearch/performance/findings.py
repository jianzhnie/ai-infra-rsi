"""Backend-neutral findings and collective timing helpers for offline artifacts."""

from autoresearch.performance.intervals import occupied_duration
from autoresearch.performance.numbers import finite_number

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
            if not isinstance(finding[field], str) or not finding[field].strip():
                raise ValueError(f"Finding {index} missing {field}")
        if type(finding["rank"]) is not int or finding["rank"] < 0:
            raise ValueError(f"Finding {index} rank must be a nonnegative integer")
        finite_number(
            finding["duration_us"], f"Finding {index} duration_us", allow_zero=True
        )
        if type(finding["critical_path"]) is not bool:
            raise ValueError(f"Finding {index} critical_path must be boolean")
        if finding["confidence"] not in ("high", "medium", "low", "unknown"):
            raise ValueError(f"Finding {index} has invalid confidence")
        next_skill = finding["next_skill"]
        if next_skill is not None and (
            not isinstance(next_skill, str) or not next_skill.strip()
        ):
            raise ValueError(f"Finding {index} next_skill must be a string or null")
    return value


def analyze_collective_intervals(events: list[dict]) -> dict:
    if not isinstance(events, list) or len(events) < 2:
        raise ValueError("Collective analysis requires at least two rank events")
    normalized = []
    collectives = set()
    for event in events:
        if not isinstance(event, dict) or set(event) != COLLECTIVE_FIELDS:
            raise ValueError("Collective event has missing or unknown fields")
        if not isinstance(event["collective"], str) or not event["collective"].strip():
            raise ValueError("Collective name is required")
        if type(event["rank"]) is not int or event["rank"] < 0:
            raise ValueError("Collective rank must be a nonnegative integer")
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
