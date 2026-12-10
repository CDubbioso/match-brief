"""Turn a match context into a validated MatchBrief with Claude.

The model must answer through a forced tool call whose input schema is the
Pydantic model, so the output is always JSON we can validate. If validation
fails, the error is sent back and the model tries again, up to MAX_ATTEMPTS
calls in total.

Code then replaces the summary and form comments with sentences built from the
context, and an LLM judge (src/judge.py) checks every claim. Failing claims are
sent back for up to MAX_REWRITES rewrites.

Usage:
    python -m src.brief 558498
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Literal

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from src.judge import judge_brief

try:
    from langfuse import observe
except ImportError:  # tracing is optional; the pipeline still runs without it
    def observe(*_args, **_kwargs):
        return lambda fn: fn

load_dotenv()

MODEL = os.environ.get("BRIEF_MODEL", "claude-haiku-5-5")
# USD per million tokens for prompts up to 100K tokens. Check the pricing page if you change model.
PRICE_IN_PER_MTOK = float(os.environ.get("PRICE_IN_PER_MTOK", "0.10"))
PRICE_OUT_PER_MTOK = float(os.environ.get("PRICE_OUT_PER_MTOK", "0.50"))
USD_TO_EUR = float(os.environ.get("USD_TO_EUR", "1.0"))  # set the current rate in .env

CONTEXT_DIR = Path("data/contexts")
BRIEF_DIR = Path("data/briefs")
MAX_ATTEMPTS = 3  # calls per brief until the output validates
MAX_REWRITES = 2  # rewrites after the judge rejects a claim
MAX_TOKENS = 2000


# --- output schema -------------------------------------------------------

class TeamForm(BaseModel):
    team: str
    comment: str = Field(description="One sentence on the team's form.")
    # last5 (e.g. 'WDWWD') is filled in by code from the context, never by the model


class KeyStat(BaseModel):
    label: str = Field(description="Short label, e.g. 'Lazio points'")
    value: str = Field(description="The raw value at source_path, copied exactly: '5' not '5th', '2-1' not '2-1 win'")
    source_path: str = Field(
        description="Dotted path to ONE single value in the context JSON, e.g. 'home.table.position', "
        "'away.last5_summary.wins', 'head_to_head.away_team.wins', 'points_gap'. Never a list or object."
    )


class MatchBrief(BaseModel):
    headline: str = Field(description="One punchy line, max 12 words")
    summary: str = Field(description="3-5 sentences previewing the match")
    home_form: TeamForm
    away_form: TeamForm
    key_stats: list[KeyStat] = Field(min_length=3, max_length=8, description="Between 3 and 8 items, never more than 8")    
    prediction: Literal["home_win", "draw", "away_win"]
    confidence: Literal["low", "medium", "high"]
    reasoning: str = Field(description="2-3 sentences justifying the prediction from the stats")


SYSTEM = """You write short, accurate football match previews.
Rules:
- Use ONLY facts present in the context JSON. Never add players, injuries, managers, seasons or history not in it.
- Never count, add or subtract yourself. Wins, draws, losses, form points, goal difference and the
  points gap are already computed in last5_summary, table and points_gap: use those numbers.
- Every number you mention in the text must also appear in key_stats with its source_path.
- Scores in last5 are always from that team's side (own goals first).
- Matches from other competitions are labelled; mention it if it matters.
Answer by calling the write_brief tool."""

TEMPLATE_RULES = """
Extra rules for this brief:
- The summary and the two form comments will be replaced by code, so write one short placeholder
  sentence for each.
- headline and reasoning may only use facts that are also in your key_stats. No scores, opponents,
  streaks or dates in them.
- No characterisations the data can't prove: no "strong home/away record", "relegation zone",
  "best attack", "evenly split". Say what the numbers are instead."""

PIPELINE_SYSTEM = SYSTEM + TEMPLATE_RULES


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return input_tokens / 1e6 * PRICE_IN_PER_MTOK + output_tokens / 1e6 * PRICE_OUT_PER_MTOK


# --- facts written by code -------------------------------------------------

def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _team_sentence(team: dict) -> str:
    if not team["last5"]:
        return f'There are no recent results for {team["name"]} in the data.'
    s = team["last5_summary"]
    last = team["last5"][-1]
    if last["result"] not in {"W", "D", "L"}:
        return (f'{team["name"]} took {s["points"]} points from their last {len(team["last5"])} matches. '
                "The score of the most recent one is missing from the data.")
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


def apply_template(brief: dict, context: dict) -> dict:
    t = template_text(context)
    brief["summary"] = t["summary"]
    brief["home_form"]["comment"] = t["home_comment"]
    brief["away_form"]["comment"] = t["away_comment"]
    return brief


# --- generation ------------------------------------------------------------

def context_message(context: dict) -> str:
    return f"Context:\n```json\n{json.dumps(context, ensure_ascii=False)}\n```"


def write_brief(client, context: dict, system: str, extra: str = "", model: str = MODEL) -> tuple[dict, dict, int]:
    """One validated brief through a forced tool call. Returns (brief, token usage, attempts)."""
    tool = {
        "name": "write_brief",
        "description": "Return the match brief.",
        "input_schema": MatchBrief.model_json_schema(),
    }
    messages = [{"role": "user", "content": context_message(context) + extra}]
    usage = {"input_tokens": 0, "output_tokens": 0}

    for attempt in range(1, MAX_ATTEMPTS + 1):
        resp = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system,
            tools=[tool],
            tool_choice={"type": "tool", "name": "write_brief"},
            messages=messages,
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
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_use.id,
                            "is_error": True,
                            "content": f"Validation failed, fix and call write_brief again:\n{err}",
                        }
                    ],
                },
            ]

    for side in ("home", "away"):  # deterministic fields come from code, not the model
        brief[f"{side}_form"]["last5"] = context[side]["last5_summary"]["form"]
    return brief, usage, attempt


def rewrite_request(brief: dict, judgement: dict) -> str:
    feedback = "\n".join(
        f'- ({c["field"]}) "{c["claim"]}": {c["verdict"]}. {c["evidence"]}' for c in judgement["failing_claims"]
    )
    return (
        f"\n\nYour previous brief:\n```json\n{json.dumps(brief, ensure_ascii=False)}\n```\n"
        f"A fact-checker found these problems:\n{feedback}\n"
        "Write a corrected brief. Fix or remove every flagged claim; keep everything else."
    )


@observe(name="generate_brief")
def generate_brief(context: dict, client: anthropic.Anthropic | None = None, use_judge: bool = True) -> dict:
    """The default pipeline: model writes, code fills in the facts, the judge checks, the model rewrites.

    If claims still fail after MAX_REWRITES, the last brief is returned with judge["passed"] False.
    """
    client = client or anthropic.Anthropic()
    started = time.time()
    usage = {"input_tokens": 0, "output_tokens": 0}
    judge_cost, attempts, rewrites = 0.0, 0, 0
    extra, judgement = "", None

    while True:
        brief, call_usage, call_attempts = write_brief(client, context, PIPELINE_SYSTEM, extra)
        brief = apply_template(brief, context)
        usage = {k: usage[k] + call_usage[k] for k in usage}
        attempts = max(attempts, call_attempts)
        if not use_judge:
            break
        judgement = judge_brief(context, brief, client)
        judge_cost += judgement["judge_cost_usd"]
        if judgement["passed"] or rewrites == MAX_REWRITES:
            break
        rewrites += 1
        extra = rewrite_request(brief, judgement)

    gen_cost = cost_usd(**usage)
    usd = gen_cost + judge_cost
    return {
        "match_id": context["match_id"],
        "model": MODEL,
        "attempts": attempts,  # most validation attempts any single call needed
        "rewrites": rewrites,
        "latency_s": round(time.time() - started, 2),
        "usage": usage,  # writer model only; the judge is priced separately
        "gen_cost_usd": round(gen_cost, 6),
        "judge_cost_usd": round(judge_cost, 6),
        "cost_usd": round(usd, 6),
        "cost_eur": round(usd * USD_TO_EUR, 6),
        "brief": brief,
        "judge": judgement,
    }


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        print(__doc__)
        sys.exit(1)
    match_id = int(argv[1])
    ctx_file = CONTEXT_DIR / f"{match_id}.json"
    if not ctx_file.exists():
        sys.exit(f"No context for {match_id}. Run: python -m src.fetch context {match_id}")

    result = generate_brief(json.loads(ctx_file.read_text(encoding="utf-8")))

    BRIEF_DIR.mkdir(parents=True, exist_ok=True)
    (BRIEF_DIR / f"{match_id}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    # the file keeps every judged claim; the terminal only shows the failing ones
    shown = {**result, "judge": {k: v for k, v in result["judge"].items() if k != "claims"}}
    print(json.dumps(shown, indent=2, ensure_ascii=False))
    if not result["judge"]["passed"]:
        print(f"WARNING: the judge still rejects some claims after {result['rewrites']} rewrites", file=sys.stderr)

    try:  # make sure traces are sent before the script exits
        from langfuse import get_client

        get_client().flush()
    except Exception:
        pass


if __name__ == "__main__":
    main(sys.argv)
