"""Call the model once for a match and save exactly what it returned, valid or not.

Usage:
    python -m src.debug_brief 565884
    python -m src.debug_brief 565884 --tries 3
"""

import argparse
import json
from pathlib import Path

import anthropic
from pydantic import ValidationError

from src.brief import MAX_TOKENS, MODEL, PIPELINE_SYSTEM, MatchBrief, context_message

OUT_DIR = Path("data/debug")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("match_id")
    parser.add_argument("--tries", type=int, default=1)
    args = parser.parse_args()

    context = json.loads(Path("data/contexts", f"{args.match_id}.json").read_text(encoding="utf-8"))
    client = anthropic.Anthropic()
    tool = {"name": "write_brief", "description": "Return the match brief.", "input_schema": MatchBrief.model_json_schema()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for t in range(1, args.tries + 1):
        resp = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=PIPELINE_SYSTEM,
            tools=[tool],
            tool_choice={"type": "tool", "name": "write_brief"},
            messages=[{"role": "user", "content": context_message(context)}],
        )
        tool_use = next(b for b in resp.content if b.type == "tool_use")
        raw = tool_use.input

        try:
            MatchBrief.model_validate(raw)
            verdict = "VALID"
        except ValidationError as err:
            verdict = f"INVALID: {err.error_count()} errors"

        out = OUT_DIR / f"{args.match_id}_try{t}.json"
        out.write_text(
            json.dumps(
                {"stop_reason": resp.stop_reason, "usage": resp.usage.model_dump(), "verdict": verdict, "raw_input": raw},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print(f"\n=== try {t}: {verdict} | stop_reason={resp.stop_reason} | output_tokens={resp.usage.output_tokens}")
        print(f"fields returned: {list(raw.keys())}")
        for key, value in raw.items():
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            print(f"\n--- {key} ({len(text)} chars) ---\n{text[:1500]}")
        print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
