# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the offline profiler analyzer from the repository root."""

import sys


def main(argv: list[str]) -> int | None:
    # Load NumPy only for the rank analysis commands.
    if argv[:1] == ["triage"]:
        from .triage import cli
    elif argv[:1] == ["bundle"]:
        from .triage import bundle as cli
    elif argv[:1] == ["compact"]:
        from . import compact as cli
    else:
        from . import cli

        return cli.main(argv)
    return cli.main(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
