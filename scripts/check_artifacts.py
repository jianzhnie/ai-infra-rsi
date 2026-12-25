"""Reject generated artifacts in the Git index, including force-added files."""

import os
import subprocess
import sys


def main() -> int:
    # Only project rules apply. Personal Git exclusions must not change CI.
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--ignored", "--exclude-from=.gitignore", "-z"],
        stdout=subprocess.PIPE,
    )
    if result.returncode:
        return result.returncode
    if not result.stdout:
        return 0
    print(
        "Remove ignored artifacts from the Git index before committing:",
        file=sys.stderr,
    )
    for path in result.stdout.split(b"\0"):
        if path:
            print(f"  {os.fsdecode(path)!r}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
