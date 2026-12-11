![tests](https://github.com/CDubbioso/match-brief/actions/workflows/tests.yml/badge.svg)

# match-brief

LLM-generated football match previews that are fact-checked against the source data, with an eval harness that measures how often the model gets things wrong.

Give it a fixture, and it fetches the league table, recent form and head-to-head record, asks Claude for a structured preview, then checks the claims in that preview against the data it was given and sends the wrong ones back for a rewrite.

![demo](docs/demo.gif)

![pipeline](docs/match-brief-pipeline.gif)

## Results

Same 20 upcoming matches (Serie A, Premier League, LaLiga, Bundesliga) for every version.

| Version  | Change                                  | Pass rate        | Briefs with errors (key stats / form / numbers) | Failed generations | Cost per brief (generation + judge) | Latency |
| -------- | --------------------------------------- | ---------------- | ----------------------------------------------- | ------------------ | ----------------------------------- | ------- |
| Baseline | LLM writes everything                   | 50% (10/20)      | 4 / 5 / 2                                       | 0                  | $0.00068                            | 4.1 s   |
| v2       | Derived stats and form computed in code | 95% (19/20)      | 0 / 0 / 0                                       | 1                  | $0.00069                            | 4.0 s   |
| v3       | Up to 3 attempts per brief (was 2)      | 95% (19/20)      | 0 / 0 / 0                                       | 1                  | $0.00072                            | 4.0 s   |
| final    | Template + judge loop                   | **100% (20/20)** | 0 / 0 / 0                                       | 0                  | $0.0207                             | 10.9 s  |

The final pass rate is checker + Sonnet judge, and 5 briefs from an earlier run of the same pipeline were also verified by hand. Baseline, v2 and v3 were scored by the checker only and have no judge cost, so their pass rates aren't directly comparable: with the judge added, v3 drops from 95% to 40% (8/20).

The one v3 failure in the table is the same match as in v2 (Paderborn vs Elversberg): a malformed tool call that still failed validation on the third attempt, this time because `home_form` was missing. In the final run every brief was generated, and 5 of 20 needed a rewrite.

The full eval run of 20 briefs costs about $0.41, almost all of it for the judge. Without the judge it was about 1.4 US cents.

## Generation strategies compared

Six ways to generate a brief, on the first 5 matches of the eval set, scored by checker + judge (`src/compare.py`).

| Variant       | What it does                                      | Pass rate  | Contradicted / unsupported claims | Cost per brief | Latency |
| ------------- | ------------------------------------------------- | ---------- | --------------------------------- | -------------- | ------- |
| current       | v3 pipeline: plain prompt, Haiku 5.5              | 40% (2/5)  | 3 / 1 of 88                       | $0.0007        | 11.2 s  |
| cited         | Every factual sentence must cite its source paths | 0% (0/5)   | 2 / 4 of 72                       | $0.0007        | 10.1 s  |
| sonnet        | v3 prompt on Sonnet 5.5                           | 80% (4/5)  | 0 / 1 of 92                       | $0.0119        | 12.9 s  |
| template      | Summary and form comments written by code         | 40% (2/5)  | 1 / 3 of 66                       | $0.0006        | 8.1 s   |
| judge_loop    | v3 pipeline + judge, up to 2 rewrites             | 100% (5/5) | 0 / 0 of 82                       | $0.0282        | 17.9 s  |
| template_loop | Template + judge loop (**the default**)           | 100% (5/5) | 0 / 0 of 68                       | $0.0166        | 11.6 s  |

`current`, `cited`, `sonnet` and `template` were run before the head-to-head context fix (see "Name context fields for the model" below), so only `judge_loop` and `template_loop` are directly comparable. Cost includes the judge only where the pipeline needs it, which is the two loops. Latency includes the judge call for every variant.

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
3. **Judge** (`src/judge.py`). Claude Sonnet 5.5 splits the text into single claims and checks each one against the context. It answers through JSON outputs (`output_config.format`), because Sonnet 5.5 doesn't support forced tool use. The schema makes it write the evidence before the verdict, and the match context is prompt-cached so rewrites of the same match are cheaper to judge. Failing claims go back to the writer for up to 2 rewrites; if some still fail, the brief is returned with `judge.passed: false`.
4. **Fact-check** (`src/factcheck.py`). Three deterministic checks, no LLM involved:
   - every key stat's path exists and holds the stated value
   - the form strings match the actual results
   - every number in the free text appears somewhere in the context
5. **Evaluate** (`src/run_eval.py`). Runs the pipeline on a frozen set of 20 matches, counts a brief as passed when both the fact-checker and the judge pass it, and writes a summary to `results/<label>.json`. `src/rescore.py` re-applies the current fact-checker to saved briefs without calling the LLM and updates the summary. It only works for runs made with the current context format: baseline, v2 and v3 cite head-to-head fields that have since been renamed, so rescoring them now would wrongly fail them.

## What I learned

**Don't ask an LLM for what code can compute.** In the baseline, the model wrote form strings with the right letters in the wrong order (`WDDWW` instead of `WDWWD`) and counted wins itself. Moving every derived number into the context and filling the form strings in code took those errors from 9 briefs to 0, at about the same cost.

**Check the source data before blaming the model.** Two problems were in the data, not the LLM:

- The API's head-to-head summary said 5 meetings but counted only 1 draw and no wins. Head-to-head is now counted from the match list itself.
- Scores were written home team first, so an away win showed as "1-2, W". Scores are now always from the team's own side.

**Check the checker.** The first baseline scored 5%, but most failures were false positives in my own fact-checker: ordinals (`5th` vs `5`), extra words (`1-6 loss at Sevilla`), years and days from dates, idioms (`six-pointer`) and negative goal differences. Fixing the checker raised the honest baseline to 50%. Reading every error before changing the prompt is what made the difference visible. The v3 run exposed one more: the checker flagged a correct kickoff time (`17:30`) as invented, so it now accepts the exact kickoff time and all runs were rescored.

**Number matching isn't fact-checking.** The deterministic checker said 95% for v3. The LLM judge then flagged wrong or unsupported claims in most of the same briefs, and only 40% (8/20) passed both. Number matching can't see a claim attached to the wrong fact, such as "a four-game winning run" for a team whose form is WWWLW.

**Name context fields for the model.** `home_team_wins` was read as "wins by whoever played at home", which caused flipped head-to-head claims: one brief gave Fulham's three wins to Brentford. Putting the team names next to the counts fixed it.

**Check the judge too.** It labelled claims "contradicted" while its own evidence said they matched, until the schema put the evidence before the verdict.

**A judge that both fixes and grades can overstate quality.** `judge_loop` scored 5/5, but a manual check found 1 error. `template_loop` was verified by hand at 5/5.

## Limitations

- The number check only tests whether a number exists in the context, not whether it's attached to the right claim. "Lazio have four wins" passes if the number 4 appears anywhere, for example as Roma's head-to-head wins. That's why the judge checks whole claims.
- The judge is an LLM too. It both drives the rewrites and scores the result, and its verdicts were spot-checked by hand, not exhaustively. Errors it misses stay invisible.
- **Claim errors pass the number check.** Real example from before the judge was added: a Paderborn vs Elversberg brief (match 565884) called Paderborn "unbeaten in their last two" before the defeat at Bayern. Their form is DDLWL, so one of those two was a loss, but the fact-checker passed it.
- **Occasional malformed tool calls.** In v2 and v3, 1 of 20 briefs failed validation on every attempt, both times for Paderborn vs Elversberg. Its context is complete, and the same match was valid on the first try in the baseline and in all three debug runs, so the failure is intermittent rather than caused by bad data. Retries don't always help: in v3 they recovered one brief of two. The final run had no failed generations.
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

python -m src.run_eval my-run            # full eval on 20 matches, asks before spending (about $0.41)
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
