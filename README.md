![tests](https://github.com/CDubbioso/match-brief/actions/workflows/tests.yml/badge.svg)

# match-brief

LLM-generated football match previews that are fact-checked against the source data, with an eval harness that measures how often the model gets things wrong.

Give it a fixture, and it fetches the league table, recent form and head-to-head record, asks Claude for a structured preview, then checks the claims in that preview against the data it was given and sends the wrong ones back for a rewrite.

![demo](docs/demo.gif)

## Results

Same 20 upcoming matches (Serie A, Premier League, LaLiga, Bundesliga) for every version.

| Version  | Change                                  | Pass rate       | Briefs with errors (key stats / form / numbers) | Failed generations | Cost per brief | Latency |
| -------- | --------------------------------------- | --------------- | ----------------------------------------------- | ------------------ | -------------- | ------- |
| Baseline | LLM writes everything                   | 50% (10/20)     | 4 / 5 / 2                                       | 0                  | $0.00068       | 4.1 s   |
| v2       | Derived stats and form computed in code | **95% (19/20)** | 0 / 0 / 0                                       | 1                  | $0.00069       | 4.0 s   |
| v3       | Up to 3 attempts per brief (was 2)      | **95% (19/20)** | 0 / 0 / 0                                       | 1                  | $0.00072       | 4.0 s   |

A brief passes when it has no fact-check errors. The one v3 failure is the same match as in v2 (Paderborn vs Elversberg): a malformed tool call that still failed validation on the third attempt, this time because `home_form` was missing. The extra attempt didn't change the pass rate; one other brief needed a retry and passed.

These three runs predate the current default pipeline (facts written by code, plus a judge loop) and were scored by the fact-checker only. Each cost about 1.4 US cents with Claude Haiku 5.5. On the first 5 matches, where a brief must also pass the judge, the new pipeline passed 5 of 5 at $0.017 per brief and the v3 pipeline passed 2 of 5 (`results/compare.json`), though v3 was measured before the head-to-head data was reworded to name the teams. It hasn't been run on all 20 matches yet; that should cost about $0.33.

## How it works

```
fetch.py            brief.py                                  judge.py
football-data API → Claude Haiku 5.5 (forced tool call)     → Claude Sonnet 5.5 checks → brief
+ cache, derived    + summary and form text written by code   every claim
stats                     ↑                                        │
                          └── failing claims, up to 2 rewrites ────┘

run_eval.py: brief → factcheck.py (3 rules) + judge verdict → pass rate, cost
```

1. **Fetch** (`src/fetch.py`). A football-data.org v4 client with an on-disk cache and rate limiting (free tier: 10 calls per minute). It builds one context per match: table row, last 5 results and head-to-head. Derived numbers (form string, wins/draws/losses, form points, goal difference, points gap) are computed here.
2. **Generate** (`src/brief.py`). Claude must answer through a forced `write_brief` tool call whose input schema is the Pydantic `MatchBrief` model, so the output is always JSON that can be validated. Each key stat has to cite a `source_path` into the context, for example `home.table.points`. Validation errors are sent back to the model for a retry. Code then replaces the summary and form comments with sentences built from the context, so the model only writes the headline, key stats, prediction and reasoning. Token usage, cost and latency are logged, and each run is traced in [Langfuse](https://langfuse.com).
3. **Judge** (`src/judge.py`). Claude Sonnet 5.5 splits the text into single claims and checks each one against the context. Failing claims go back to the writer for up to 2 rewrites. If some still fail, the brief is returned with `judge.passed: false`.
4. **Fact-check** (`src/factcheck.py`). Three deterministic checks, no LLM involved:
   - every key stat's path exists and holds the stated value
   - the form strings match the actual results
   - every number in the free text appears somewhere in the context
5. **Evaluate** (`src/run_eval.py`). Runs the pipeline on a frozen set of 20 matches, counts a brief as passed when both the fact-checker and the judge pass it, and writes a summary to `results/<label>.json`. `src/rescore.py` re-applies the current fact-checker to saved briefs without calling the LLM and updates the summary, so old and new runs are scored by the same rules.

## What I learned

**Don't ask an LLM for what code can compute.** In the baseline, the model wrote form strings with the right letters in the wrong order (`WDDWW` instead of `WDWWD`) and counted wins itself. Moving every derived number into the context and filling the form strings in code took those errors from 9 briefs to 0, at about the same cost.

**Check the source data before blaming the model.** Two problems were in the data, not the LLM:

- The API's head-to-head summary said 5 meetings but counted only 1 draw and no wins. Head-to-head is now counted from the match list itself.
- Scores were written home team first, so an away win showed as "1-2, W". Scores are now always from the team's own side.

**Check the checker.** The first baseline scored 5%, but most failures were false positives in my own fact-checker: ordinals (`5th` vs `5`), extra words (`1-6 loss at Sevilla`), years and days from dates, idioms (`six-pointer`) and negative goal differences. Fixing the checker raised the honest baseline to 50%. Reading every error before changing the prompt is what made the difference visible. The v3 run exposed one more: the checker flagged a correct kickoff time (`17:30`) as invented, so it now accepts the exact kickoff time and all runs were rescored.

## Limitations

- The number check only tests whether a number exists in the context, not whether it's attached to the right claim. "Lazio have four wins" passes if the number 4 appears anywhere, for example as Roma's head-to-head wins. That's why the judge checks whole claims.
- The judge both drives the rewrites and scores the result, so a high pass rate partly means "the writer satisfied this judge". Errors the judge misses stay invisible, and its verdicts haven't been compared with human labels.
- **Claim errors pass the number check.** Before the judge was added, running Paderborn vs Elversberg (match 565884) three times with `src/debug_brief.py` gave three valid briefs that all pass the fact-checker, but one of them still had problems:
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

python -m src.run_eval my-run            # full eval on 20 matches, asks before spending (about $0.33)
python -m src.show_errors my-run         # every checker and judge error
python -m src.rescore my-run             # re-score it after changing the checker
python -m pytest -q                      # 44 tests, no API calls
```

## Project structure

```
src/
  fetch.py        API client, cache, context builder
  brief.py        default pipeline: Claude call, code-written facts, judge loop, cost logging
  judge.py        LLM judge: checks every claim against the context
  llm.py          structured JSON output helper
  factcheck.py    deterministic fact-checker
  run_eval.py     eval harness on a frozen match set
  rescore.py      re-score saved briefs with the current checker
  show_errors.py  list errors by check
  compare.py      compare generation strategies, scored by the judge
  debug_brief.py  save raw model output for one match
tests/            pytest suite
results/          eval summaries per run
docs/             demo GIF and the VHS tape that renders it
```

## Data

Football data provided by the [Football-Data.org](https://www.football-data.org) API.

## License

MIT
