# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# .agents/skills/training-inference-change/references/torchtitan/LICENSE file.

"""Offline activation log comparison."""

from .logs import OpEntry, parse_log
from .matching import match_entries
from .report import generate_html

__all__ = ["OpEntry", "generate_html", "match_entries", "parse_log"]
