"""Run the full pipeline on a fixed set of matches and score it.

The first run picks the eval set (upcoming matches spread over several
competitions) and freezes it in data/eval_set.json, so every later run is
compared on exactly the same matches. A brief passes when both the fact-checker
and the judge find no errors.

Usage:
    python -m src.run_eval baseline              # 20 matches, SA + PL + PD + BL1
    python -m src.run_eval baseline --n 10
    python -m src.run_eval prompt-v2             # same matches, new label
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from src.brief import generate_brief
from src.factcheck import factcheck
from src.fetch import CONTEXT_DIR, FootballDataClient, build_context

EVAL_SET = Path("data/eval_set.json")
RUNS_DIR = Path("data/runs")
RESULTS_DIR = Path("results")
EST_COST_PER_BRIEF = 0.017  # template_loop mean in results/compare.json (5 matches)
DEFAULT_COMPETITIONS = ["SA", "PL", "PD", "BL1"]


def pick_eval_set(client: FootballDataClient, n: int, competitions: list[str]) -> list[int]:
    if EVAL_SET.exists():
        return json.loads(EVAL_SET.read_text())["match_ids"]
    per_comp = -(-n // len(competitions))  # ceiling division
    ids: list[int] = []
    for comp in competitions:
        ids += [m["id"] for m in client.upcoming_matches(comp)[:per_comp]]
    ids = ids[:n]
    EVAL_SET.parent.mkdir(parents=True, exist_ok=True)
    EVAL_SET.write_text(json.dumps({"competitions": competitions, "match_ids": ids}, indent=2))
    return ids


def load_or_build_context(client: FootballDataClient, match_id: int) -> dict:
    path = CONTEXT_DIR / f"{match_id}.json"
    if path.exists():
        context = json.loads(path.read_text(encoding="utf-8"))
        if "last5_summary" in context["home"]:
            return context
        # older context format: rebuild it from the API cache (no new API calls)
    else:
        print(f"  fetching context for {match_id} (slow the first time, cached after)")
    return build_context(client, match_id)


def summarise(label: str, rows: list[dict]) -> dict:
    """Score a run. Failed generations count as failed briefs in the pass rate."""
    ok = [r for r in rows if not r["failed_generation"]]
    error_counts = Counter()
    for r in ok:
        error_counts.update({k: 1 for k, v in r["errors"].items() if v})

    summary = {
        "label": label,
        "n": len(rows),
        "pass_rate": round(sum(r["passed"] for r in rows) / len(rows), 3),
        "briefs_with_error": {k: error_counts.get(k, 0) for k in ("key_stats", "form", "numbers")},
        "generation_failures": len(rows) - len(ok),
        "retries_needed": sum(r["attempts"] > 1 for r in ok),
        "mean_cost_usd": round(statistics.mean(r["cost_usd"] for r in ok), 6) if ok else None,
        "total_cost_usd": round(sum(r["cost_usd"] for r in ok), 4),
        "mean_latency_s": round(statistics.mean(r["latency_s"] for r in ok), 2) if ok else None,
    }
    judged = [r for r in ok if "judge_passed" in r]
    if judged:  # runs from before the judge was part of the pipeline don't have these
        summary |= {
            "briefs_failing_judge": sum(not r["judge_passed"] for r in judged),
            "claims_checked": sum(r["n_claims"] for r in judged),
            "contradicted_claims": sum(r["n_contradicted"] for r in judged),
            "unsupported_claims": sum(r["n_unsupported"] for r in judged),
            "briefs_rewritten": sum(r["rewrites"] > 0 for r in judged),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("label", help="name for this run, e.g. baseline or prompt-v2")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--competitions", nargs="+", default=DEFAULT_COMPETITIONS)
    parser.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    args = parser.parse_args()

    client = FootballDataClient()
    match_ids = pick_eval_set(client, args.n, args.competitions)
    print(f"{len(match_ids)} matches, writer + judge: estimated ${EST_COST_PER_BRIEF * len(match_ids):.2f}")
    if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
        return
    run_dir = RUNS_DIR / args.label
    run_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, match_id in enumerate(match_ids, 1):
        context = load_or_build_context(client, match_id)
        title = f'{context["home"]["name"]} vs {context["away"]["name"]}'
        try:
            result = generate_brief(context)
        except Exception as err:  # a crash counts as a failed brief, not a crashed eval
            print(f"[{i:>2}/{len(match_ids)}] {title}: GENERATION FAILED ({err})")
            rows.append({"match_id": match_id, "passed": False, "failed_generation": True, "errors": {}})
            continue

        report = factcheck(context, result["brief"])
        (run_dir / f"{match_id}.json").write_text(
            json.dumps({**result, "factcheck": report}, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        judge = result["judge"]
        passed = report["passed"] and judge["passed"]
        print(
            f'[{i:>2}/{len(match_ids)}] {title}: {"PASS" if passed else "FAIL"}  checker errors {report["n_errors"]}'
            f'  judge {judge["n_contradicted"]}c/{judge["n_unsupported"]}u  rewrites {result["rewrites"]}'
        )
        rows.append(
            {
                "match_id": match_id,
                "passed": passed,
                "failed_generation": False,
                "errors": {k: len(v) for k, v in report["checks"].items()},
                "cost_usd": result["cost_usd"],
                "latency_s": result["latency_s"],
                "attempts": result["attempts"],
                "rewrites": result["rewrites"],
                "judge_passed": judge["passed"],
                **{k: judge[k] for k in ("n_claims", "n_contradicted", "n_unsupported")},
            }
        )

    summary = summarise(args.label, rows)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{args.label}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))

    print("\n" + json.dumps(summary, indent=2))
    e = summary["briefs_with_error"]
    print(
        "\nREADME row:\n"
        f'| {args.label} | {summary["pass_rate"]:.0%} | {e["key_stats"]} | {e["form"]} | {e["numbers"]} '
        f'| {summary.get("contradicted_claims", 0)} / {summary.get("unsupported_claims", 0)} '
        f'| ${summary["mean_cost_usd"]} | {summary["mean_latency_s"]} s |'
    )

    try:
        from langfuse import get_client

        get_client().flush()
    except Exception:
        pass


if __name__ == "__main__":
    main()
