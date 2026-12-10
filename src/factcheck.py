"""Check a generated brief against the context it was built from.

Three deterministic checks, no LLM needed:
  1. key_stats: every source_path exists and holds the stated value
  2. form: last5 strings match the W/D/L results in the context
  3. numbers: every number in the free text (digits or words up to twenty)
     appears somewhere in the context

Usage:
    python -m src.factcheck 558498
"""

from __future__ import annotations

import json
from multiprocessing import context
import re
import sys
from pathlib import Path

CONTEXT_DIR = Path("data/contexts")
BRIEF_DIR = Path("data/briefs")

NUMBER_WORDS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}


def resolve(context: dict, path: str):
    node = context
    for part in path.split("."):
        if isinstance(node, list):
            node = node[int(part)]
        else:
            node = node[part]
    return node


def normalise(value) -> str:
    """'5th' -> '5', '1-6 loss at Sevilla' -> '1-6', ' 36 ' -> '36'."""
    text = str(value).strip()
    first = text.split()[0] if text else text
    return re.sub(r"^(\d+)(st|nd|rd|th)$", r"\1", first)


def check_key_stats(context: dict, brief: dict) -> list[str]:
    """Wrong values and paths that point at a dict/list (a number the checker cannot verify)."""
    errors = []
    for stat in brief["key_stats"]:
        try:
            actual = resolve(context, stat["source_path"])
        except (KeyError, IndexError, ValueError, TypeError):
            errors.append(f'key_stat "{stat["label"]}": path {stat["source_path"]} does not exist')
            continue
        if isinstance(actual, (dict, list)):
            errors.append(f'key_stat "{stat["label"]}": path {stat["source_path"]} is not a single value (unverifiable)')
        elif normalise(stat["value"]) != normalise(actual):
            errors.append(f'key_stat "{stat["label"]}": says {stat["value"]}, context has {actual}')
    return errors


def check_form(context: dict, brief: dict) -> list[str]:
    errors = []
    for side in ("home", "away"):
        expected = "".join(m["result"] for m in context[side]["last5"])
        got = brief[f"{side}_form"]["last5"]
        if got != expected:
            errors.append(f"{side}_form.last5: says {got}, context has {expected}")
    return errors


def _numbers_in_text(text: str) -> set[int]:
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text)  # ISO dates
    text = re.sub(
        r"\b\d{1,2} (January|February|March|April|May|June|July|August|September|October|November|December)\b",
        " ", text,
    )  # '12 December'
    nums = {int(n) for n in re.findall(r"\b\d+\b", text)}
    words = re.findall(r"\b([a-z]+)\b(?!-)", text.lower())  # skip 'six-pointer'
    nums |= {NUMBER_WORDS[w] for w in words if w in NUMBER_WORDS}
    return nums


def _numbers_in_context(context: dict) -> set[int]:
    found: set[int] = set()

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "match_id":
                    continue
                if k in {"kickoff_utc", "date"}:  # allow years, not days or months
                    found.add(int(str(v)[:4]))
                    continue
                walk(v)
        elif isinstance(node, list):
            found.add(len(node))
            for v in node:
                walk(v)
        elif isinstance(node, bool):
            return
        elif isinstance(node, int):
            found.add(abs(node))
        elif isinstance(node, str):
            found.update(int(n) for n in re.findall(r"\d+", node))

    walk(context)
    return found


def check_numbers(context: dict, brief: dict) -> list[str]:
    text = " ".join(
        [brief["headline"], brief["summary"], brief["reasoning"],
         brief["home_form"]["comment"], brief["away_form"]["comment"]]
    )
    allowed = _numbers_in_context(context)
    kickoff = context.get("kickoff_utc", "")[11:16]  # 'HH:MM'
    # Drop only the exact kickoff time: allowing its hour and minute as plain numbers would hide real errors.
    checked = re.sub(rf"(?<![\d:]){kickoff}(?![\d:])", " ", text) if kickoff else text
    unsupported = sorted(n for n in _numbers_in_text(checked) if n not in allowed)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    errors = []
    for n in unsupported:
        word = next((w for w, i in NUMBER_WORDS.items() if i == n), None)
        hit = next(
            (s for s in sentences if re.search(rf"\b{n}\b", s) or (word and re.search(rf"\b{word}\b", s, re.I))),
            "",
        )
        errors.append(f'number {n} is not in the context: "{hit.strip()}"')
    return errors

def factcheck(context: dict, brief: dict) -> dict:
    results = {
        "key_stats": check_key_stats(context, brief),
        "form": check_form(context, brief),
        "numbers": check_numbers(context, brief),
    }
    errors = [e for errs in results.values() for e in errs]
    return {"passed": not errors, "n_errors": len(errors), "checks": results}


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        print(__doc__)
        sys.exit(1)
    match_id = argv[1]
    context = json.loads((CONTEXT_DIR / f"{match_id}.json").read_text(encoding="utf-8"))
    result = json.loads((BRIEF_DIR / f"{match_id}.json").read_text(encoding="utf-8"))
    report = factcheck(context, result["brief"])
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv)
