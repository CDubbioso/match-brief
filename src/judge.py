"""LLM-as-judge: check every factual claim in a brief against the match context.

The deterministic fact-checker only tests whether a number exists somewhere in
the context. The judge reads each sentence, splits it into claims and checks
each claim (who, what, score, direction) against the context.

Usage:
    python -m src.judge debug 565884     # judge the saved debug_brief outputs
    python -m src.judge run v3           # judge every brief of an eval run
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Literal

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from src.llm import json_call

load_dotenv()

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "claude-sonnet-5-5")
JUDGE_PRICE_IN = float(os.environ.get("JUDGE_PRICE_IN_PER_MTOK", "2.0"))
JUDGE_PRICE_OUT = float(os.environ.get("JUDGE_PRICE_OUT_PER_MTOK", "10.0"))
JUDGE_EFFORT = os.environ.get("JUDGE_EFFORT", "low")
# prompt caching: writes cost 1.25x input, reads 0.1x input
JUDGE_PRICE_CACHE_WRITE = JUDGE_PRICE_IN * 1.25
JUDGE_PRICE_CACHE_READ = JUDGE_PRICE_IN * 0.1


class Claim(BaseModel):
    field: str = Field(description="Which brief field the claim is in: headline, summary, home_form.comment, away_form.comment or reasoning")
    claim: str = Field(description="One atomic factual claim, quoted or closely paraphrased")
    evidence: str = Field(description="Max 25 words: the context path(s) and values, then whether they match the claim")
    verdict: Literal["supported", "contradicted", "unsupported"] = Field(
        description="Decided AFTER the evidence and consistent with it: if the evidence says it matches, this is supported")


class Judgement(BaseModel):
    claims: list[Claim]


JUDGE_SYSTEM = """You are a strict fact-checker for football match previews.
You get a CONTEXT (the only allowed source of truth) and a BRIEF written from it.

For the fields headline, summary, home_form.comment, away_form.comment and reasoning:
1. Split the text into atomic factual claims (one fact each: a score, a result, an opponent,
   a venue, a count, a ranking, a comparison, a streak, a date).
2. Check each claim against the context and give a verdict:
   - supported: the context states it, or it follows by simple, correct arithmetic or counting
   - contradicted: the context says something different (wrong score, wrong opponent, wrong
     order of results, wrong direction of a comparison, flipped score)
   - unsupported: the context does not contain the information (players, injuries, history,
     tactics, "best attack in the league" when only two teams are in the context)
Rules:
- Scores in last5 are from that team's side: own goals first. In English, "a 1-0 defeat",
  "lost 5-0" and "a 0-5 loss" all describe the same result. A score is only contradicted if the
  goals or the result are wrong (e.g. "won 1-0" when they lost 0-1, or "2-0" when it was 3-0).
- last5 is ordered oldest to newest; "most recent" means the last item.
- Do not judge opinions, predictions, confidence words or idioms ("six-pointer", "tight clash").
  Only list factual claims.
- The brief's own prediction or pick (e.g. "the pick is a home win") is not a factual claim; skip it.
- Keep evidence short (max 25 words), especially for supported claims.
- Write the evidence first, then the verdict. If your evidence concludes that the claim
  matches the context, the verdict MUST be supported.
- Be strict: if you are unsure, say unsupported and explain.
Answer with JSON matching the schema."""


def judge_brief(context: dict, brief: dict, client: anthropic.Anthropic | None = None) -> dict:
    client = client or anthropic.Anthropic()
    text_fields = {
        "headline": brief["headline"],
        "summary": brief["summary"],
        "home_form.comment": brief["home_form"]["comment"],
        "away_form.comment": brief["away_form"]["comment"],
        "reasoning": brief["reasoning"],
    }
    judgement, resp = json_call(
        client,
        model=JUDGE_MODEL,
        system=JUDGE_SYSTEM,
        messages=[{
            "role": "user",
            "content": [
                # the context is identical for every brief of the same match: cache it
                {"type": "text", "text": f"CONTEXT:\n```json\n{json.dumps(context, ensure_ascii=False, sort_keys=True)}\n```",
                 "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": f"BRIEF:\n```json\n{json.dumps(text_fields, ensure_ascii=False)}\n```"},
            ],
        }],
        schema_model=Judgement,
        max_tokens=8000,
        effort=JUDGE_EFFORT,
    )
    claims = [c.model_dump() for c in judgement.claims]
    bad = [c for c in claims if c["verdict"] != "supported"]
    u = resp.usage
    cost = (
        u.input_tokens / 1e6 * JUDGE_PRICE_IN
        + (getattr(u, "cache_creation_input_tokens", 0) or 0) / 1e6 * JUDGE_PRICE_CACHE_WRITE
        + (getattr(u, "cache_read_input_tokens", 0) or 0) / 1e6 * JUDGE_PRICE_CACHE_READ
        + u.output_tokens / 1e6 * JUDGE_PRICE_OUT
    )
    return {
        "passed": not bad,
        "n_claims": len(claims),
        "n_contradicted": sum(c["verdict"] == "contradicted" for c in claims),
        "n_unsupported": sum(c["verdict"] == "unsupported" for c in claims),
        "failing_claims": bad,
        "claims": claims,
        "judge_cost_usd": round(cost, 6),
        "cache_read_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
    }


def _print_result(name: str, result: dict) -> None:
    status = "PASS" if result["passed"] else f'FAIL ({result["n_contradicted"]} contradicted, {result["n_unsupported"]} unsupported)'
    print(f"\n=== {name}: {status} | {result['n_claims']} claims | judge ${result['judge_cost_usd']}")
    for c in result["failing_claims"]:
        print(f'  [{c["verdict"]}] ({c["field"]}) {c["claim"]}\n      -> {c["evidence"]}')


def main(argv: list[str]) -> None:
    if len(argv) != 3 or argv[1] not in {"debug", "run"}:
        print(__doc__)
        sys.exit(1)
    client = anthropic.Anthropic()

    if argv[1] == "debug":
        match_id = argv[2]
        context = json.loads(Path("data/contexts", f"{match_id}.json").read_text(encoding="utf-8"))
        for f in sorted(Path("data/debug").glob(f"{match_id}_try*.json")):
            brief = json.loads(f.read_text(encoding="utf-8"))["raw_input"]
            _print_result(f.stem, judge_brief(context, brief, client))
        return

    label = argv[2]
    files = sorted(Path("data/runs", label).glob("*.json"))
    n_pass, total_cost, both_pass = 0, 0.0, 0
    for f in files:
        run = json.loads(f.read_text(encoding="utf-8"))
        context = json.loads(Path("data/contexts", f.name).read_text(encoding="utf-8"))
        result = judge_brief(context, run["brief"], client)
        run["judge"] = result
        f.write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
        _print_result(f.stem, result)
        n_pass += result["passed"]
        both_pass += result["passed"] and run["factcheck"]["passed"]
        total_cost += result["judge_cost_usd"]

    n = 20  # the eval set size; failed generations have no file and count as failures
    print(f"\n{label}: judge passes {n_pass}/{len(files)} generated briefs")
    print(f"{label}: fact-checker AND judge pass {both_pass}/{n} ({both_pass / n:.0%})")
    print(f"judge cost: ${total_cost:.4f}")


if __name__ == "__main__":
    main(sys.argv)
