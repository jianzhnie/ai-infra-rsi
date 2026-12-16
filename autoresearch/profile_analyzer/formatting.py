# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Display labels, percentages and truncation shared across profiler reports."""

HOST_LABELS = {
    "gc": "gc",
    "allocator_cache_release": "cache-release",
    "device_sync_event_wait": "sync-wait",
    "blocking_allocation": "blocking-alloc",
    "host_device_copy_wait": "h<->d-copy",
    "comm_host_call": "comm-host",
    "data_loading": "data-load",
    "checkpoint_io": "ckpt-io",
    "optimizer_cpu_step": "optim-cpu",
    "kernel_launch_bound": "launch-bound",
    "python_other": "py-other",
}


def pct(part: float, whole: float) -> float:
    return 100.0 * part / whole if whole else 0.0


def trunc(value: object, limit: int) -> str:
    text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."
