"""The default pipeline and the eval, end to end with a fake Anthropic client: no API calls, no cost."""

import json
import sys
from types import SimpleNamespace

import pytest

from src import brief as brief_module
from src import rescore, run_eval
from src.brief import MAX_REWRITES, generate_brief
from tests.test_compare import CONTEXT
from tests.test_compare_offline import GOOD_BRIEF, FakeMessages


class RecordingMessages(FakeMessages):
    """Fails the first n judgements and keeps the prompts sent to the writer."""

    def __init__(self, failures: int):
        super().__init__(judge_fails_first=False)
        self.failures = failures
        self.writer_prompts = []

    def create(self, **kwargs):
        if "tools" in kwargs:
            self.writer_prompts.append(kwargs["messages"][0]["content"])
        else:
            self.judge_fails_first = self.judge_calls < self.failures
            if self.judge_fails_first:
                self.judge_calls += 1
                claim = {"field": "headline", "claim": "BAD CLAIM", "evidence": "not in context", "verdict": "unsupported"}
                resp = super().create(**kwargs)
                self.judge_calls -= 1
                resp.content[0].text = json.dumps({"claims": [claim]})
                return resp
        return super().create(**kwargs)


def test_code_writes_the_facts_and_judge_cost_is_counted():
    fake = RecordingMessages(failures=0)
    r = generate_brief(CONTEXT, SimpleNamespace(messages=fake))
    assert r["brief"]["summary"].startswith("Lazio (1st, 36 points) host Roma")
    assert r["brief"]["home_form"]["last5"] == "WDWWD"
    assert r["brief"]["headline"] == GOOD_BRIEF["headline"]  # still written by the model
    assert (r["rewrites"], fake.judge_calls) == (0, 1)
    assert r["cost_usd"] == pytest.approx(r["gen_cost_usd"] + r["judge_cost_usd"])
    assert r["judge_cost_usd"] > 0


def test_failing_claim_is_sent_back_and_usage_adds_up():
    fake = RecordingMessages(failures=1)
    r = generate_brief(CONTEXT, SimpleNamespace(messages=fake))
    assert r["rewrites"] == 1 and r["judge"]["passed"]
    assert "BAD CLAIM" not in fake.writer_prompts[0] and "BAD CLAIM" in fake.writer_prompts[1]
    assert r["usage"] == {"input_tokens": 2000, "output_tokens": 1000}
    assert r["brief"]["summary"].startswith("Lazio (1st, 36 points)")  # template re-applied after the rewrite


def test_stops_after_max_rewrites_and_reports_the_failure():
    fake = RecordingMessages(failures=99)
    r = generate_brief(CONTEXT, SimpleNamespace(messages=fake))
    assert r["rewrites"] == MAX_REWRITES == 2
    assert len(fake.writer_prompts) == 3
    assert not r["judge"]["passed"]


@pytest.mark.parametrize("failures, expected", [(0, 1.0), (99, 0.0)])
def test_eval_needs_the_judge_to_pass_and_rescore_keeps_its_verdict(tmp_path, monkeypatch, failures, expected):
    contexts = tmp_path / "contexts"
    contexts.mkdir()
    (contexts / "1.json").write_text(json.dumps(CONTEXT))
    (tmp_path / "eval_set.json").write_text(json.dumps({"match_ids": [1]}))
    monkeypatch.setattr(run_eval, "FootballDataClient", lambda: None)
    monkeypatch.setattr(run_eval, "EVAL_SET", tmp_path / "eval_set.json")
    for module in (run_eval, rescore):
        monkeypatch.setattr(module, "CONTEXT_DIR", contexts)
        monkeypatch.setattr(module, "RUNS_DIR", tmp_path / "runs")
        monkeypatch.setattr(module, "RESULTS_DIR", tmp_path / "results")
    client = SimpleNamespace(messages=RecordingMessages(failures))
    monkeypatch.setattr(brief_module.anthropic, "Anthropic", lambda: client)
    monkeypatch.setattr(sys, "argv", ["run_eval", "t", "--yes"])

    run_eval.main()

    saved = json.loads((tmp_path / "results" / "t.json").read_text())["summary"]
    assert saved["pass_rate"] == expected
    assert saved["briefs_failing_judge"] == 1 - expected
    assert rescore.rescore("t") == saved
