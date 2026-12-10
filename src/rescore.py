"""Re-run the fact-checker on briefs that already exist, without calling the LLM.

The judge is not re-run: its saved verdict still counts.

Use it after fixing a bug in the checker, so an old run is scored by the same
rules as a new one. Updates data/runs/<label>/ and results/<label>.json.

Usage:
    python -m src.rescore baseline v2
"""

import json
import sys

from src.factcheck import factcheck
from src.fetch import CONTEXT_DIR
from src.run_eval import RESULTS_DIR, RUNS_DIR, summarise


def rescore(label: str) -> dict:
    results_file = RESULTS_DIR / f"{label}.json"
    rows = json.loads(results_file.read_text(encoding="utf-8"))["rows"]
    for row in rows:
        if row["failed_generation"]:  # no brief to check, still counts as a failure
            continue
        name = f'{row["match_id"]}.json'
        run_file = RUNS_DIR / label / name
        run = json.loads(run_file.read_text(encoding="utf-8"))
        context = json.loads((CONTEXT_DIR / name).read_text(encoding="utf-8"))
        report = factcheck(context, run["brief"])
        run["factcheck"] = report
        run_file.write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
        row["passed"] = report["passed"] and row.get("judge_passed", True)  # keep the saved judge verdict
        row["errors"] = {k: len(v) for k, v in report["checks"].items()}

    summary = summarise(label, rows)
    results_file.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    for run_label in sys.argv[1:] or ["baseline"]:
        print(json.dumps(rescore(run_label), indent=2))
