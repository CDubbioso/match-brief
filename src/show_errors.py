"""Print every fact-check error from a run, grouped by check.

Usage:
    python -m src.show_errors baseline
"""

import json
import sys
from pathlib import Path


def main(label: str) -> None:
    by_check: dict[str, list[str]] = {}
    for f in sorted(Path("data/runs", label).glob("*.json")):
        run = json.loads(f.read_text(encoding="utf-8"))
        for check, errors in run["factcheck"]["checks"].items():
            by_check.setdefault(check, []).extend(f"{f.stem}: {e}" for e in errors)

    for check, errors in by_check.items():
        print(f"\n=== {check} ({len(errors)} errors) ===")
        for e in errors:
            print("  " + e)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "baseline")
