"""Compare generation strategies on the frozen eval set, scored by the judge.

Variants:
  current     the v3 pipeline as it is (Haiku 5.5, current prompt)
  cited       every factual sentence must cite its source paths; facts outside key_stats forbidden
  sonnet      the current prompt on a stronger model (Sonnet 5.5)
  template    facts written by code; the model only writes headline, key stats, prediction, reasoning
  judge_loop  current pipeline + judge; failing claims are sent back for up to 2 rewrites

Usage:
    python -m src.compare                          # all variants, 20 matches
    python -m src.compare --variants current template --n 5
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
from pathlib import Path

import anthropic
from pydantic import ValidationError

from src.brief import SYSTEM, MatchBrief
from src.factcheck import factcheck
from src.judge import judge_brief
from src.llm import json_call

EVAL_SET = Path("data/eval_set.json")
CONTEXT_DIR = Path("data/contexts")
OUT_DIR = Path("data/compare")
RESULTS = Path("results/compare.json")

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
PRICES = {HAIKU: (0.10, 0.50), SONNET: (2.0, 10.0)}  # USD per million tokens (in, out)
SONNET_EFFORT = os.environ.get("SONNET_EFFORT", "medium")
MAX_ATTEMPTS = 3
ALL_VARIANTS = ["current", "cited", "sonnet", "template", "judge_loop"]

CITED_RULES = """
Extra rules for this brief:
- Every factual sentence in headline, summary, comments and reasoning must end with its sources in
  square brackets, e.g. "Lazio are top on 36 points [home.table.position, home.table.points]."
- Only state facts you can point to with a path. If you cannot cite it, leave it out.
- Prefer fewer, safer sentences over more detail."""

TEMPLATE_RULES = """
Extra rules for this brief:
- The summary and the two form comments will be replaced by code, so write one short placeholder
  sentence for each.
- headline and reasoning may only use facts that are also in your key_stats. No scores, opponents,
  streaks or dates in them."""


# --- generation ----------------------------------------------------------

def _cost(model: str, usage: dict) -> float:
    p_in, p_out = PRICES[model]
    return usage["input_tokens"] / 1e6 * p_in + usage["output_tokens"] / 1e6 * p_out


def _generate(client, context: dict, model: str, system: str, user_extra: str = "") -> tuple[dict, dict, int]:
    tool = {"name": "write_brief", "description": "Return the match brief.", "input_schema": MatchBrief.model_json_schema()}
    content = f"Context:\n```json\n{json.dumps(context, ensure_ascii=False)}\n```" + user_extra
    messages = [{"role": "user", "content": content}]
    usage = {"input_tokens": 0, "output_tokens": 0}

    if model == SONNET:  # no forced tool use on Sonnet 5.5: use JSON outputs instead
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                parsed, resp = json_call(client, model=model, system=system, messages=messages,
                                         schema_model=MatchBrief, max_tokens=4000, effort=SONNET_EFFORT)
                usage["input_tokens"] += resp.usage.input_tokens
                usage["output_tokens"] += resp.usage.output_tokens
                brief = parsed.model_dump()
                break
            except (ValidationError, ValueError):
                if attempt == MAX_ATTEMPTS:
                    raise
        for side in ("home", "away"):
            brief[f"{side}_form"]["last5"] = context[side]["last5_summary"]["form"]
        return brief, usage, attempt

    for attempt in range(1, MAX_ATTEMPTS + 1):
        resp = client.messages.create(
            model=model, max_tokens=2000, system=system, tools=[tool],
            tool_choice={"type": "tool", "name": "write_brief"}, messages=messages,
        )
        usage["input_tokens"] += resp.usage.input_tokens
        usage["output_tokens"] += resp.usage.output_tokens
        tool_use = next(b for b in resp.content if b.type == "tool_use")
        try:
            brief = MatchBrief.model_validate(tool_use.input).model_dump()
            break
        except ValidationError as err:
            if attempt == MAX_ATTEMPTS:
                raise
            messages += [
                {"role": "assistant", "content": resp.content},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use.id, "is_error": True,
                                              "content": f"Validation failed, fix and call write_brief again:\n{err}"}]},
            ]

    for side in ("home", "away"):
        brief[f"{side}_form"]["last5"] = context[side]["last5_summary"]["form"]
    return brief, usage, attempt


def _strip_citations(brief: dict) -> dict:
    def clean(s: str) -> str:
        return re.sub(r"\s*\[[^\]]*\]", "", s).strip()

    brief["headline"], brief["summary"], brief["reasoning"] = map(clean, (brief["headline"], brief["summary"], brief["reasoning"]))
    for side in ("home", "away"):
        brief[f"{side}_form"]["comment"] = clean(brief[f"{side}_form"]["comment"])
    return brief


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _team_sentence(team: dict) -> str:
    s = team["last5_summary"]
    last = team["last5"][-1]
    result_word = {"W": "a win", "D": "a draw", "L": "a defeat"}[last["result"]]
    return (f'{team["name"]} took {s["points"]} points from their last five ({s["form"]}: '
            f'{s["wins"]} wins, {s["draws"]} draws, {s["losses"]} defeats). Their most recent match was '
            f'{result_word}, {last["score"]} {"at home to" if last["venue"] == "home" else "away at"} {last["opponent"]}.')


def template_text(context: dict) -> dict:
    """Facts written by code from the context: correct by construction."""
    h, a = context["home"], context["away"]
    parts = []
    if h["table"] and a["table"]:
        parts.append(f'{h["name"]} ({_ordinal(h["table"]["position"])}, {h["table"]["points"]} points) host '
                     f'{a["name"]} ({_ordinal(a["table"]["position"])}, {a["table"]["points"]} points) in the '
                     f'{context["competition"]}, a gap of {context.get("points_gap", "?")} points.')
    h2h = context["head_to_head"]
    if h2h["matches"]:
        parts.append(f'In their last {h2h["matches"]} meetings, {h["name"]} won {h2h["home_team_wins"]}, '
                     f'{h2h["draws"]} were drawn and {a["name"]} won {h2h["away_team_wins"]}.')
    else:
        parts.append("There are no recent meetings between the two sides in the data.")
    return {"summary": " ".join(parts), "home_comment": _team_sentence(h), "away_comment": _team_sentence(a)}


def run_variant(variant: str, client, context: dict) -> dict:
    started = time.time()
    model = SONNET if variant == "sonnet" else HAIKU
    gen_cost, judge_cost, rewrites = 0.0, 0.0, 0

    if variant in {"current", "sonnet", "judge_loop"}:
        brief, usage, attempts = _generate(client, context, model, SYSTEM)
    elif variant == "cited":
        brief, usage, attempts = _generate(client, context, model, SYSTEM + CITED_RULES)
        brief = _strip_citations(brief)
    elif variant == "template":
        brief, usage, attempts = _generate(client, context, model, SYSTEM + TEMPLATE_RULES)
        t = template_text(context)
        brief["summary"] = t["summary"]
        brief["home_form"]["comment"] = t["home_comment"]
        brief["away_form"]["comment"] = t["away_comment"]
    else:
        raise ValueError(variant)
    gen_cost += _cost(model, usage)

    judgement = judge_brief(context, brief, client)
    judge_cost += judgement["judge_cost_usd"]

    while variant == "judge_loop" and not judgement["passed"] and rewrites < 2:
        rewrites += 1
        feedback = "\n".join(f'- ({c["field"]}) "{c["claim"]}": {c["verdict"]}. {c["evidence"]}' for c in judgement["failing_claims"])
        extra = (f"\n\nYour previous brief:\n```json\n{json.dumps(brief, ensure_ascii=False)}\n```\n"
                 f"A fact-checker found these problems:\n{feedback}\n"
                 "Write a corrected brief. Fix or remove every flagged claim; keep everything else.")
        brief, usage, _ = _generate(client, context, model, SYSTEM, extra)
        gen_cost += _cost(model, usage)
        judgement = judge_brief(context, brief, client)
        judge_cost += judgement["judge_cost_usd"]

    return {
        "variant": variant,
        "model": model,
        "brief": brief,
        "factcheck": factcheck(context, brief),
        "judge": judgement,
        "attempts": attempts,
        "rewrites": rewrites,
        "gen_cost_usd": round(gen_cost, 6),
        # the judge_loop variant needs the judge in production, the others only use it for scoring
        "production_cost_usd": round(gen_cost + (judge_cost if variant == "judge_loop" else 0), 6),
        "latency_s": round(time.time() - started, 2),
    }


# --- comparison ----------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=ALL_VARIANTS, choices=ALL_VARIANTS)
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()

    match_ids = json.loads(EVAL_SET.read_text())["match_ids"][: args.n]
    client = anthropic.Anthropic()
    summaries = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}

    for variant in args.variants:
        out_dir = OUT_DIR / variant
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        print(f"\n##### {variant}")
        for i, match_id in enumerate(match_ids, 1):
            context = json.loads((CONTEXT_DIR / f"{match_id}.json").read_text(encoding="utf-8"))
            try:
                r = run_variant(variant, client, context)
            except Exception as err:
                print(f"[{i:>2}] {match_id}: GENERATION FAILED ({str(err)[:80]})")
                rows.append({"ok": False})
                continue
            (out_dir / f"{match_id}.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
            ok = r["factcheck"]["passed"] and r["judge"]["passed"]
            print(f'[{i:>2}] {match_id}: {"PASS" if ok else "FAIL"} '
                  f'(contradicted {r["judge"]["n_contradicted"]}, unsupported {r["judge"]["n_unsupported"]}, '
                  f'rewrites {r["rewrites"]})')
            rows.append({"ok": ok, **{k: r[k] for k in ("production_cost_usd", "latency_s", "rewrites")},
                         "n_claims": r["judge"]["n_claims"], "contradicted": r["judge"]["n_contradicted"],
                         "unsupported": r["judge"]["n_unsupported"]})

        done = [r for r in rows if "n_claims" in r]
        summaries[variant] = {
            "n": len(rows),
            "pass_rate": round(sum(r["ok"] for r in rows) / len(rows), 3),
            "generation_failures": len(rows) - len(done),
            "claims_checked": sum(r["n_claims"] for r in done),
            "contradicted_claims": sum(r["contradicted"] for r in done),
            "unsupported_claims": sum(r["unsupported"] for r in done),
            "mean_cost_usd": round(statistics.mean(r["production_cost_usd"] for r in done), 6) if done else None,
            "mean_latency_s": round(statistics.mean(r["latency_s"] for r in done), 2) if done else None,
        }

    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(summaries, indent=2))

    print("\n| Variant | Pass rate (checker + judge) | Contradicted / unsupported claims | Failed generations | Cost per brief | Latency |")
    print("| --- | --- | --- | --- | --- | --- |")
    for v, s in summaries.items():
        print(f'| {v} | {s["pass_rate"]:.0%} | {s["contradicted_claims"]} / {s["unsupported_claims"]} of {s["claims_checked"]} '
              f'| {s["generation_failures"]} | ${s["mean_cost_usd"]} | {s["mean_latency_s"]} s |')


if __name__ == "__main__":
    main()
