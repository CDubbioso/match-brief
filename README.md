![tests](https://github.com/CDubbioso/match-brief/actions/workflows/tests.yml/badge.svg)

# match-brief

LLM-generated football match previews that are fact-checked against the source data, with an eval harness that measures how often the model gets things wrong.

Give it a fixture, and it fetches the league table, recent form and head-to-head record, asks Claude for a structured preview, then checks every number in that preview against the data it was given.

![demo](docs/demo.gif)

## Results

Same 20 upcoming matches (Serie A, Premier League, LaLiga, Bundesliga) for every version.

| Version  | Change                                  | Pass rate       | Briefs with errors (key stats / form / numbers) | Failed generations | Cost per brief | Latency |
| -------- | --------------------------------------- | --------------- | ----------------------------------------------- | ------------------ | -------------- | ------- |
| Baseline | LLM writes everything                   | 50% (10/20)     | 4 / 5 / 2                                       | 0                  | $0.00068       | 4.1 s   |
| v2       | Derived stats and form computed in code | **95% (19/20)** | 0 / 0 / 0                                       | 1                  | $0.00069       | 4.0 s   |
| v3       | Up to 3 attempts per brief (was 2)      | **95% (19/20)** | 0 / 0 / 0                                       | 1                  | $0.00072       | 4.0 s   |

A brief passes when it has no fact-check errors. The one v3 failure is the same match as in v2 (Paderborn vs Elversberg): a malformed tool call that still failed validation on the third attempt, this time because `home_form` was missing. The extra attempt didn't change the pass rate; one other brief needed a retry and passed.

The full eval run of 20 briefs costs about 1.4 US cents with Claude Haiku 5.5.

## How it works

```
fetch.py          brief.py              factcheck.py           run_eval.py
football-data  →  context JSON  →  Claude (forced tool call)  →  checks  →  scores per run
API + cache       + derived stats     Pydantic MatchBrief        3 rules     pass rate, cost
```

1. **Fetch** (`src/fetch.py`). A football-data.org v4 client with an on-disk cache and rate limiting (free tier: 10 calls per minute). It builds one context per match: table row, last 5 results and head-to-head. Derived numbers (form string, wins/draws/losses, form points, goal difference, points gap) are computed here.
2. **Generate** (`src/brief.py`). Claude must answer through a forced `write_brief` tool call whose input schema is the Pydantic `MatchBrief` model, so the output is always JSON that can be validated. Each key stat has to cite a `source_path` into the context, for example `home.table.points`. Validation errors are sent back to the model for a retry. Token usage, cost and latency are logged, and each run is traced in [Langfuse](https://langfuse.com).
3. **Fact-check** (`src/factcheck.py`). Three deterministic checks, no LLM involved:
   - every key stat's path exists and holds the stated value
   - the form strings match the actual results
   - every number in the free text appears somewhere in the context
4. **Evaluate** (`src/run_eval.py`). Runs the pipeline on a frozen set of 20 matches and writes a summary to `results/<label>.json`. `src/rescore.py` re-applies the current fact-checker to saved briefs without calling the LLM and updates the summary, so old and new runs are scored by the same rules.

## What I learned

**Don't ask an LLM for what code can compute.** In the baseline, the model wrote form strings with the right letters in the wrong order (`WDDWW` instead of `WDWWD`) and counted wins itself. Moving every derived number into the context and filling the form strings in code took those errors from 9 briefs to 0, at about the same cost.

**Check the source data before blaming the model.** Two problems were in the data, not the LLM:

- The API's head-to-head summary said 5 meetings but counted only 1 draw and no wins. Head-to-head is now counted from the match list itself.
- Scores were written home team first, so an away win showed as "1-2, W". Scores are now always from the team's own side.

**Check the checker.** The first baseline scored 5%, but most failures were false positives in my own fact-checker: ordinals (`5th` vs `5`), extra words (`1-6 loss at Sevilla`), years and days from dates, idioms (`six-pointer`) and negative goal differences. Fixing the checker raised the honest baseline to 50%. Reading every error before changing the prompt is what made the difference visible. The v3 run exposed one more: the checker flagged a correct kickoff time (`17:30`) as invented, so it now accepts the exact kickoff time and all runs were rescored.

## Limitations

- The number check only tests whether a number exists in the context, not whether it's attached to the right claim. "Lazio have four wins" passes if the number 4 appears anywhere, for example as Roma's head-to-head wins. Claim-level checking needs an LLM-as-judge, which is the next step.
- **Claim errors pass the number check.** Running Paderborn vs Elversberg (match 565884) three times with `src/debug_brief.py` gave three valid briefs that all pass the fact-checker, but one of them still had problems:
  - It called Paderborn unbeaten in their last two before the defeat at Bayern. Their form is DDLWL, so one of those two was a loss (0-4 at Leverkusen).
  - It wrote "a 5-0 loss at Köln" for Elversberg and "a 1-0 defeat at Bayern" for Paderborn. The results are right, but the scores should be 0-5 and 0-1, own goals first.
- **Occasional malformed tool calls.** In v2 and v3, 1 of 20 briefs failed validation on every attempt, both times for Paderborn vs Elversberg. Its context is complete, and the same match was valid on the first try in the baseline and in all three debug runs, so the failure is intermittent rather than caused by bad data. Retries don't always help: in v3 they recovered one brief of two.
- 20 matches is a small eval set. Differences of one or two briefs are noise.
- The eval set and generated briefs live in `data/`, which is not in the repo. A fresh clone picks its own 20 upcoming matches on the first eval run, so its scores aren't directly comparable with the table above.
- The free API tier has no player data, so briefs cover teams only.

## Run it yourself

Requires Python 3.12, a [football-data.org](https://www.football-data.org) token, an Anthropic API key and (optionally) a Langfuse project.

```bash
conda create -n match-brief python=3.12 -y
conda activate match-brief
pip install -r requirements.txt

cp .env.example .env          # then fill in your keys

python -m src.fetch upcoming SA          # list upcoming Serie A matches
python -m src.fetch context <match_id>   # build a match context
python -m src.brief <match_id>           # generate a brief
python -m src.factcheck <match_id>       # fact-check it

python -m src.run_eval my-run            # full eval on 20 matches
python -m src.show_errors my-run         # every error, grouped by check
python -m src.rescore my-run             # re-score it after changing the checker
python -m pytest -q                      # 23 tests
```

## Project structure

```
src/
  fetch.py        API client, cache, context builder
  brief.py        Claude call, Pydantic schema, cost logging
  factcheck.py    deterministic fact-checker
  run_eval.py     eval harness on a frozen match set
  rescore.py      re-score saved briefs with the current checker
  show_errors.py  list errors by check
  debug_brief.py  save raw model output for one match
tests/            pytest suite
results/          eval summaries per run
docs/             demo GIF and the VHS tape that renders it
```

## Data

Football data provided by the [Football-Data.org](https://www.football-data.org) API.

## License

MIT
