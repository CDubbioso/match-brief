"""Compare generation strategies on the frozen eval set, scored by the judge.

Variants:
  current     the v3 pipeline as it is (Haiku 5.5, current prompt)
  cited       every factual sentence must cite its source paths; facts outside key_stats forbidden
  sonnet      the current prompt on a stronger model (Sonnet 5.5)
  template    facts written by code; the model only writes headline, key stats, prediction, reasoning
  judge_loop  current pipeline + judge; failing claims are sent back for up to 2 rewrites
  template_loop  template + judge loop: code writes the facts, rewrites only touch headline/reasoning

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
ALL_VARIANTS = ["current", "cited", "sonnet", "template", "judge_loop", "template_loop"]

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
  streaks or dates in them.
- No characterisations the data can't prove: no "strong home/away record", "relegation zone",
  "best attack", "evenly split". Say what the numbers are instead."""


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
        parts.append(f'In their last {h2h["matches"]} meetings, {h["name"]} won {h2h["home_team"]["wins"]}, '
                     f'{h2h["draws"]} were drawn and {a["name"]} won {h2h["away_team"]["wins"]}.')
    else:
        parts.append("There are no recent meetings between the two sides in the data.")
    return {"summary": " ".join(parts), "home_comment": _team_sentence(h), "away_comment": _team_sentence(a)}


def _apply_template(brief: dict, context: dict) -> dict:
    t = template_text(context)
    brief["summary"] = t["summary"]
    brief["home_form"]["comment"] = t["home_comment"]
    brief["away_form"]["comment"] = t["away_comment"]
    return brief


def run_variant(variant: str, client, context: dict, use_judge: bool = True) -> dict:
    started = time.time()
    model = SONNET if variant == "sonnet" else HAIKU
    gen_cost, judge_cost, rewrites = 0.0, 0.0, 0

    if variant in {"current", "sonnet", "judge_loop"}:
        brief, usage, attempts = _generate(client, context, model, SYSTEM)
    elif variant == "cited":
        brief, usage, attempts = _generate(client, context, model, SYSTEM + CITED_RULES)
        brief = _strip_citations(brief)
    elif variant in {"template", "template_loop"}:
        brief, usage, attempts = _generate(client, context, model, SYSTEM + TEMPLATE_RULES)
        brief = _apply_template(brief, context)
    else:
        raise ValueError(variant)
    gen_cost += _cost(model, usage)

    if not use_judge:  # dry run: generation + deterministic checker only
        judgement = {"passed": True, "n_claims": 0, "n_contradicted": 0, "n_unsupported": 0,
                     "failing_claims": [], "claims": [], "judge_cost_usd": 0.0}
    else:
        judgement = judge_brief(context, brief, client)
        judge_cost += judgement["judge_cost_usd"]

    looping = variant in {"judge_loop", "template_loop"}
    while use_judge and looping and not judgement["passed"] and rewrites < 2:
        rewrites += 1
        feedback = "\n".join(f'- ({c["field"]}) "{c["claim"]}": {c["verdict"]}. {c["evidence"]}' for c in judgement["failing_claims"])
        extra = (f"\n\nYour previous brief:\n```json\n{json.dumps(brief, ensure_ascii=False)}\n```\n"
                 f"A fact-checker found these problems:\n{feedback}\n"
                 "Write a corrected brief. Fix or remove every flagged claim; keep everything else.")
        system = SYSTEM + TEMPLATE_RULES if variant == "template_loop" else SYSTEM
        brief, usage, _ = _generate(client, context, model, system, extra)
        if variant == "template_loop":
            brief = _apply_template(brief, context)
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
        "production_cost_usd": round(gen_cost + (judge_cost if looping else 0), 6),
        "judge_cost_usd": round(judge_cost, 6),
        "latency_s": round(time.time() - started, 2),
    }


# --- comparison ----------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=ALL_VARIANTS, choices=ALL_VARIANTS)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--no-judge", action="store_true", help="dry run: generation + checker only (about 1 cent)")
    parser.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    args = parser.parse_args()

    match_ids = json.loads(EVAL_SET.read_text())["match_ids"][: args.n]
    use_judge = not args.no_judge

    # rough estimate: Haiku brief ~$0.0008, Sonnet brief ~$0.012, judge ~$0.010 with caching,
    # judge_loop ~1 rewrite on average (one extra brief + judge)
    per_match = sum({"current": 0.0008, "cited": 0.0008, "template": 0.0008, "sonnet": 0.012,
                     "judge_loop": 0.002, "template_loop": 0.002}[v] for v in args.variants)
    if use_judge:
        loops = sum(v in {"judge_loop", "template_loop"} for v in args.variants)
        per_match += 0.012 * (len(args.variants) + loops)
    estimate = per_match * len(match_ids)
    print(f"{len(args.variants)} variants x {len(match_ids)} matches, judge {'on' if use_judge else 'OFF'}: "
          f"estimated ${estimate:.2f}")
    if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
        return

    client = anthropic.Anthropic()
    rows = {v: [] for v in args.variants}
    spent = 0.0

    # match-outer loop: all judge calls for one match run back to back, so the cached context is reused
    for i, match_id in enumerate(match_ids, 1):
        context = json.loads((CONTEXT_DIR / f"{match_id}.json").read_text(encoding="utf-8"))
        print(f'\n[{i:>2}/{len(match_ids)}] {context["home"]["name"]} vs {context["away"]["name"]}')
        for variant in args.variants:
            out_dir = OUT_DIR / variant
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                r = run_variant(variant, client, context, use_judge)
            except Exception as err:
                print(f"   {variant:<11} GENERATION FAILED ({str(err)[:80]})")
                rows[variant].append({"ok": False})
                continue
            if use_judge:
                (out_dir / f"{match_id}.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
            spent += r["gen_cost_usd"] + r["judge_cost_usd"]
            ok = r["factcheck"]["passed"] and r["judge"]["passed"]
            print(f'   {variant:<11} {"PASS" if ok else "FAIL"}  checker {"ok" if r["factcheck"]["passed"] else "FAIL"}'
                  f'  judge {r["judge"]["n_contradicted"]}c/{r["judge"]["n_unsupported"]}u  rewrites {r["rewrites"]}')
            rows[variant].append({"ok": ok, **{k: r[k] for k in ("production_cost_usd", "latency_s", "rewrites")},
                                  "n_claims": r["judge"]["n_claims"], "contradicted": r["judge"]["n_contradicted"],
                                  "unsupported": r["judge"]["n_unsupported"]})
        print(f"   spent so far: ${spent:.3f}")

    if not use_judge:
        print(f"\nDry run done, ${spent:.3f}. Nothing saved. Re-run without --no-judge for the real comparison.")
        return

    summaries = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for variant, vrows in rows.items():
        done = [r for r in vrows if "n_claims" in r]
        summaries[variant] = {
            "n": len(vrows),
            "pass_rate": round(sum(r["ok"] for r in vrows) / len(vrows), 3),
            "generation_failures": len(vrows) - len(done),
            "claims_checked": sum(r["n_claims"] for r in done),
            "contradicted_claims": sum(r["contradicted"] for r in done),
            "unsupported_claims": sum(r["unsupported"] for r in done),
            "mean_cost_usd": round(statistics.mean(r["production_cost_usd"] for r in done), 6) if done else None,
            "mean_latency_s": round(statistics.mean(r["latency_s"] for r in done), 2) if done else None,
        }
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(summaries, indent=2))

    print(f"\nTotal spent: ${spent:.3f}")
    print("\n| Variant | Pass rate (checker + judge) | Contradicted / unsupported claims | Failed generations | Cost per brief | Latency |")
    print("| --- | --- | --- | --- | --- | --- |")
    for v, s_ in summaries.items():
        print(f'| {v} | {s_["pass_rate"]:.0%} | {s_["contradicted_claims"]} / {s_["unsupported_claims"]} of {s_["claims_checked"]} '
              f'| {s_["generation_failures"]} | ${s_["mean_cost_usd"]} | {s_["mean_latency_s"]} s |')


if __name__ == "__main__":
    main()
