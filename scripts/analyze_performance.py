"""Run offline performance analyses; use --help to list subcommands."""

import sys
from pathlib import Path

if __package__:
    from autoresearch.performance.cli import main
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autoresearch.performance.cli import main

if __name__ == "__main__":
    main()
