"""Re-run the fact-checker on briefs that already exist, without calling the LLM.

Use it after fixing a bug in the checker, so an old run is scored by the same
rules as a new one.

Usage:
    python -m src.rescore baseline
"""

import json
import sys
from collections import Counter
from pathlib import Path

from src.factcheck import factcheck
from src.fetch import CONTEXT_DIR


def main(label: str) -> None:
    files = sorted(Path("data/runs", label).glob("*.json"))
    passed, with_error = 0, Counter()
    for f in files:
        run = json.loads(f.read_text(encoding="utf-8"))
        context = json.loads((CONTEXT_DIR / f.name).read_text(encoding="utf-8"))
        report = factcheck(context, run["brief"])
        run["factcheck"] = report
        f.write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
        passed += report["passed"]
        with_error.update({k: 1 for k, v in report["checks"].items() if v})

    n = len(files)
    print(f"{label}: {passed}/{n} passed ({passed / n:.0%})")
    print(f"briefs with error: key_stats {with_error['key_stats']}, form {with_error['form']}, numbers {with_error['numbers']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "baseline")
