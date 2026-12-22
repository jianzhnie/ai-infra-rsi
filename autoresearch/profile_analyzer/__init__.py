# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Profile analyzer: conserved step-time decomposition of PyTorch profiler traces, per rank.

Modules: trace_io (JSON/gzip), compact (trace merging), replay_lanes and pipeline_flows (display copies),
triage (event selection, kernel attribution, overlap, fusion and Markdown reports),
formatting (shared report labels and numeric display),
parse (trace -> arrays + cache), intervals (interval algebra), taxonomy (name classification),
decompose (per-rank buckets, phases, idle attribution), comm (parallel dims, bus bandwidth),
memory (device timelines and host cleanup), pipeline (cross-rank views), overview (key facts),
report (detailed text), rank_analysis (workers and caching), cli (argument parsing).
"""
