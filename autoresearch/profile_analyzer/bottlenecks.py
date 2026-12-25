"""Form falsifiable hypotheses from conserved time on the slowest ranks."""

# The suggested investigation must distinguish exposed time from a root cause.
PROBES = {
    "compute": (
        "kernel-microbenchmark",
        "Compute on the observed chain may limit this step.",
        "Check matched shapes and dispatch. Faster kernels with unchanged unprofiled step time weaken this hypothesis.",
    ),
    "comm_exposed": (
        "profile-collective-communication",
        "Exposed collective time may reflect late peers or transfer time.",
        "Align the same collective and process group. If arrival skew explains the interval, do not attribute it to link throughput.",
    ),
    "memcpy_exposed": (
        "optimize-data-path",
        "Exposed device copies may delay the next consumer.",
        "Verify transfer direction and consumer dependencies. If copies can move without changing completion, reject the stall hypothesis.",
    ),
    "host_total": (
        "llm-torch-profiler-analysis",
        "Host work coincides with GPU idle time and may delay submission.",
        "Inspect driver threads and launch correlations. Already queued work or a blocking device wait weakens the host submission hypothesis.",
    ),
}


def bottleneck(step, row):
    """Abstain on ties, idle gaps or absent stream evidence instead of routing by raw kernel sums."""
    buckets = row["buckets_us"]
    chain = row["critical_path"]
    resources = (*PROBES, "fine_idle", "unattributed_idle")
    maximum = max(buckets[k] for k in resources)
    leaders = [k for k in resources if buckets[k] == maximum]
    detail = {
        "rank": row["rank"],
        "dominant_buckets": leaders,
        "wall_bucket_us": maximum,
    }
    reason = None
    if chain["status"] == "unknown":
        reason = chain["reason"]
    elif len(leaders) != 1:
        reason = "tied_wall_buckets"
    elif leaders[0] not in PROBES:
        reason = "unexplained_idle"
    elif leaders[0] != "host_total" and not chain["exposed_us"][leaders[0]]:
        reason = "dominant_bucket_off_observed_path"
    if reason:
        return {**detail, "status": "unknown", "reason": reason}, None
    bucket = leaders[0]
    on_chain = bucket != "host_total"
    duration = chain["exposed_us"][bucket] if on_chain else maximum
    skill, hypothesis, falsifier = PROBES[bucket]
    finding = {
        "rank": row["rank"],
        "phase": f"ProfilerStep#{step}/{bucket}",
        "source_artifact": row["artifact_id"],
        "shape": "unknown",
        "duration_us": duration,
        "confidence": "low",
        "critical_path": on_chain,
        "hypothesis": hypothesis,
        "next_skill": skill,
    }
    return {**detail, "status": "hypothesis", "falsifier": falsifier}, finding
