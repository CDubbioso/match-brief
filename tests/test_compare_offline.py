"""Runs every comparison variant end to end with a fake Anthropic client: no API calls, no cost."""

import json
from types import SimpleNamespace

import pytest

from src.compare import ALL_VARIANTS, run_variant
from tests.test_compare import CONTEXT

GOOD_BRIEF = {
    "headline": "Leaders Lazio host Roma",
    "summary": "Lazio are 1st on 36 points [home.table.points].",
    "home_form": {"team": "Lazio", "comment": "Lazio took 11 points from their last five."},
    "away_form": {"team": "Roma", "comment": "Roma drew their last match."},
    "key_stats": [
        {"label": "Lazio points", "value": "36", "source_path": "home.table.points"},
        {"label": "Roma points", "value": "33", "source_path": "away.table.points"},
        {"label": "Gap", "value": "3", "source_path": "points_gap"},
    ],
    "prediction": "home_win",
    "confidence": "low",
    "reasoning": "Lazio lead by 3 points.",
}


def _usage():
    return SimpleNamespace(input_tokens=1000, output_tokens=500, cache_creation_input_tokens=0,
                           cache_read_input_tokens=0, model_dump=lambda: {})


class FakeMessages:
    def __init__(self, judge_fails_first: bool):
        self.judge_calls = 0
        self.judge_fails_first = judge_fails_first

    def create(self, **kwargs):
        if "output_config" in kwargs and "format" in kwargs["output_config"]:
            schema = kwargs["output_config"]["format"]["schema"]
            if "claims" in schema.get("properties", {}):  # the judge
                self.judge_calls += 1
                fail = self.judge_fails_first and self.judge_calls == 1
                claims = [{"field": "summary", "claim": "Lazio are 1st", "evidence": "home.table.position = 1",
                           "verdict": "contradicted" if fail else "supported"}]
                text = json.dumps({"claims": claims})
            else:  # Sonnet generation through JSON outputs
                text = json.dumps(GOOD_BRIEF)
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], usage=_usage())
        # Haiku generation through a forced tool call
        block = SimpleNamespace(type="tool_use", input=json.loads(json.dumps(GOOD_BRIEF)), id="t1")
        return SimpleNamespace(content=[block], usage=_usage(), stop_reason="tool_use")


@pytest.mark.parametrize("variant", ALL_VARIANTS)
def test_every_variant_runs_offline(variant):
    client = SimpleNamespace(messages=FakeMessages(judge_fails_first=False))
    r = run_variant(variant, client, CONTEXT)
    assert r["brief"]["home_form"]["last5"] == "WDWWD"
    assert r["judge"]["passed"]
    assert "[" not in r["brief"]["summary"] or variant not in {"cited", "template"}


def test_template_overwrites_text_with_code():
    client = SimpleNamespace(messages=FakeMessages(judge_fails_first=False))
    r = run_variant("template", client, CONTEXT)
    assert r["brief"]["summary"].startswith("Lazio (1st, 36 points) host Roma")


def test_judge_loop_rewrites_after_a_failing_judgement():
    fake = FakeMessages(judge_fails_first=True)
    r = run_variant("judge_loop", SimpleNamespace(messages=fake), CONTEXT)
    assert r["rewrites"] == 1
    assert r["judge"]["passed"]
    assert r["production_cost_usd"] > r["gen_cost_usd"]  # judge cost counts in production


def test_dry_run_makes_no_judge_calls():
    fake = FakeMessages(judge_fails_first=False)
    r = run_variant("current", SimpleNamespace(messages=fake), CONTEXT, use_judge=False)
    assert fake.judge_calls == 0
    assert r["judge_cost_usd"] == 0
