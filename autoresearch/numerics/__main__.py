# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# docs/skill-catalog.md file.

"""Compare two activation logs and write a self-contained HTML report."""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

from autoresearch.common.validation import output_aliases_input

from . import match_entries, parse_log
from .report import iter_html


def _read_overrides(path: Path) -> dict[str, str]:
    overrides = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for number, raw in enumerate(stream, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                fields = next(csv.reader([line], skipinitialspace=True, strict=True))
            except csv.Error as exc:
                raise ValueError(f"{path}:{number}: invalid override: {exc}") from exc
            if len(fields) != 2 or not all(field.strip() for field in fields):
                raise ValueError(f"{path}:{number}: expected two nonempty CSV keys")
            left, right = (field.strip() for field in fields)
            if left in overrides:
                raise ValueError(f"{path}:{number}: duplicate override for {left}")
            overrides[left] = right
    return overrides


def _write_report(output: Path, chunks, overwrite: bool) -> None:
    if not overwrite:
        with output.open("x", encoding="utf-8") as stream:
            stream.writelines(chunks)
        return
    # Preserve the previous report even if a later row cannot be rendered.
    with NamedTemporaryFile(
        "w", dir=output.parent, encoding="utf-8", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.writelines(chunks)
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(
        prog="python3 -m autoresearch.numerics", description=__doc__
    )
    parser.add_argument("eager", help="First log file")
    parser.add_argument("traced", help="Second log file")
    parser.add_argument(
        "-o", "--output", default="numerics_diff.html", help="Output HTML file"
    )
    parser.add_argument(
        "--name1",
        default="run1",
        help="Display name for the first log (default: run1)",
    )
    parser.add_argument(
        "--name2",
        default="run2",
        help="Display name for the second log (default: run2)",
    )
    parser.add_argument(
        "--override",
        default=None,
        help=(
            "Path to a CSV of forced matches: each non-empty line is "
            "'<log1_key>, <log2_key>'.  Applied before the automated "
            "matching passes; matching pairs are rendered with the "
            "'manual override' strategy chip.  Lines starting with '#' "
            "are ignored."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing report, never an input",
    )
    args = parser.parse_args()

    try:
        _compare(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


def _compare(args):
    output = Path(args.output)
    inputs = [Path(args.eager), Path(args.traced)]
    if args.override:
        inputs.append(Path(args.override))
    if output_aliases_input(output, inputs):
        raise ValueError("output must not replace an input log or override file")
    if output.exists() and not args.overwrite:
        raise ValueError("output already exists; use a new path or --overwrite")

    overrides = {}
    if args.override:
        overrides = _read_overrides(Path(args.override))
        print(f"Loaded {len(overrides)} override(s) from {args.override}")

    eager, skipped_eager = parse_log(args.eager)
    traced, skipped_traced = parse_log(args.traced)
    for path, entries in ((args.eager, eager), (args.traced, traced)):
        if not entries or not any(
            entry.stats or entry.output_hash or entry.input_hashes for entry in entries
        ):
            raise ValueError(f"no captured activation statistics in {path}")
        if any(entry.phase not in {"forward", "backward"} for entry in entries):
            raise ValueError(f"unsupported activation phase in {path}")
    results = match_entries(eager, traced, overrides=overrides)
    chunks = iter_html(
        results,
        args.eager,
        args.traced,
        name1=args.name1,
        name2=args.name2,
        skipped1=skipped_eager,
        skipped2=skipped_traced,
    )

    _write_report(output, chunks, args.overwrite)
    print(f"Wrote {args.output} ({len(results)} entries)")


if __name__ == "__main__":
    main()
