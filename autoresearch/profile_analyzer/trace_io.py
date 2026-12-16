# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch trace file conventions shared by streaming and whole-file readers."""

import gzip
import json
import os


def is_trace_file(name: str) -> bool:
    return name.endswith((".trace.json", ".trace.json.gz"))


def open_trace(path: str | os.PathLike[str]):
    opener = gzip.open if os.fspath(path).endswith(".gz") else open
    return opener(path, "rb")


def load_trace_json(path: str | os.PathLike[str]) -> dict | list:
    with open_trace(path) as stream:
        return json.load(stream)
