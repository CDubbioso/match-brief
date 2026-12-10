"""Turn a match context into a validated MatchBrief with Claude.

The model must answer through a forced tool call whose input schema is the
Pydantic model, so the output is always JSON we can validate. If validation
fails, the error is sent back and the model tries again, up to MAX_ATTEMPTS
calls in total.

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
MAX_ATTEMPTS = 3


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
        "'away.last5_summary.wins', 'head_to_head.away_team_wins', 'points_gap'. Never a list or object."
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


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return input_tokens / 1e6 * PRICE_IN_PER_MTOK + output_tokens / 1e6 * PRICE_OUT_PER_MTOK


@observe(name="generate_brief")
def generate_brief(context: dict, client: anthropic.Anthropic | None = None) -> dict:
    client = client or anthropic.Anthropic()
    tool = {
        "name": "write_brief",
        "description": "Return the match brief.",
        "input_schema": MatchBrief.model_json_schema(),
    }
    messages = [{"role": "user", "content": f"Context:\n```json\n{json.dumps(context, ensure_ascii=False)}\n```"}]
    usage = {"input_tokens": 0, "output_tokens": 0}
    started = time.time()

    for attempt in range(1, MAX_ATTEMPTS + 1):
        resp = client.messages.create(
            model=MODEL,
            max_tokens=1500,
            system=SYSTEM,
            tools=[tool],
            tool_choice={"type": "tool", "name": "write_brief"},
            messages=messages,
        )
        usage["input_tokens"] += resp.usage.input_tokens
        usage["output_tokens"] += resp.usage.output_tokens
        tool_use = next(b for b in resp.content if b.type == "tool_use")

        try:
            brief = MatchBrief.model_validate(tool_use.input)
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

    data = brief.model_dump()
    for side in ("home", "away"):  # deterministic fields come from code, not the model
        data[f"{side}_form"]["last5"] = context[side]["last5_summary"]["form"]

    usd = cost_usd(**usage)
    return {
        "match_id": context["match_id"],
        "model": MODEL,
        "attempts": attempt,
        "latency_s": round(time.time() - started, 2),
        "usage": usage,
        "cost_usd": round(usd, 6),
        "cost_eur": round(usd * USD_TO_EUR, 6),
        "brief": data,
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
    print(json.dumps(result, indent=2, ensure_ascii=False))

    try:  # make sure traces are sent before the script exits
        from langfuse import get_client

        get_client().flush()
    except Exception:
        pass


if __name__ == "__main__":
    main(sys.argv)
