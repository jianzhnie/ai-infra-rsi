# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# .agents/skills/training-inference-change/references/torchtitan/LICENSE file.

"""Compare two activation logs and write a self-contained HTML report."""

import argparse
from pathlib import Path

from . import generate_html, match_entries, parse_log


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

    output = Path(args.output)
    inputs = [Path(args.eager), Path(args.traced)]
    if args.override:
        inputs.append(Path(args.override))
    for path in inputs:
        if output.resolve() == path.resolve() or (
            output.exists() and path.exists() and output.samefile(path)
        ):
            parser.error("output must not replace an input log or override file")
    if output.exists() and not args.overwrite:
        parser.error("output already exists; use a new path or --overwrite")

    overrides: dict[str, str] = {}
    if args.override:
        with open(args.override, encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(",", 1)
                if len(parts) != 2:
                    continue
                overrides[parts[0].strip()] = parts[1].strip()
        print(f"Loaded {len(overrides)} override(s) from {args.override}")

    eager, skipped_eager = parse_log(args.eager)
    traced, skipped_traced = parse_log(args.traced)
    for path, entries in ((args.eager, eager), (args.traced, traced)):
        if not entries or not any(
            entry.stats or entry.output_hash or entry.input_hashes for entry in entries
        ):
            parser.error(f"no captured activation statistics in {path}")
        if any(entry.phase not in {"forward", "backward"} for entry in entries):
            parser.error(f"unsupported activation phase in {path}")
    results = match_entries(eager, traced, overrides=overrides)
    html_content = generate_html(
        results,
        args.eager,
        args.traced,
        name1=args.name1,
        name2=args.name2,
        skipped1=skipped_eager,
        skipped2=skipped_traced,
    )

    with output.open("w" if args.overwrite else "x", encoding="utf-8") as f:
        f.write(html_content)
    print(f"Wrote {args.output} ({len(results)} entries)")


if __name__ == "__main__":
    main()
