"""Bind named microbenchmark cases to exact GPU events in verified rank traces."""

from autoresearch.common.validation import (
    exact_fields,
    nonnegative_integer,
    require_list_size,
    required_text,
)


class KernelEvents:
    """Retain only requested original events, in declaration order."""

    def __init__(self, targets, world, steps):
        require_list_size(targets, "kernel_events", 1)
        self.targets = {}
        self.events = {}
        step_ids = set(steps)
        for row in targets:
            exact_fields(
                row, {"case_id", "rank", "step", "name", "event_index"}, "kernel event"
            )
            rank = nonnegative_integer(row["rank"], "kernel rank")
            step = nonnegative_integer(row["step"], "kernel step")
            index = nonnegative_integer(row["event_index"], "event_index")
            required_text(row["name"], "kernel name")
            required_text(row["case_id"], "case_id")
            key = rank, index
            if rank >= world or step not in step_ids or key in self.targets:
                raise ValueError(
                    "Duplicate kernel event or rank/step outside trace plan"
                )
            self.targets[key] = row

    def track(self, rank, events):
        for index, event in enumerate(events):
            yield event
            # The parser checks event types and intervals before resuming.
            key = rank, index
            if key in self.targets:
                self.events[key] = event

    def report(self, steps):
        aligned = {s["step"]: s["ranks"] for s in steps}
        result = []
        for key, target in self.targets.items():
            rank, index = key
            row = aligned[target["step"]][rank]
            event = self.events.get(key, {})
            args = event.get("args") or {}
            if (
                event.get("ph") != "X"
                or event.get("cat") != "kernel"
                or event.get("name") != target["name"]
                or event.get("pid") is None
                or "device" not in args
                or "stream" not in args
                or event["dur"] <= 0
                or event["ts"] < row["start_us"]
                or event["ts"] + event["dur"] > row["end_us"]
            ):
                raise ValueError(f"Missing or inconsistent GPU kernel event {key}")
            chain = row["critical_path"]
            on_chain = (
                None
                if chain["status"] == "unknown"
                else index in chain["event_indices"]
            )
            result.append(
                {
                    **target,
                    "artifact_id": row["artifact_id"],
                    "device": args["device"],
                    "stream": args["stream"],
                    "duration_us": event["dur"],
                    "on_observed_chain": on_chain,
                }
            )
        return result
