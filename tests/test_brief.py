import pytest
from pydantic import ValidationError

from src.brief import MatchBrief, cost_usd

VALID = {
    "headline": "Leaders Lazio host a Roma side that owns the derby",
    "summary": "Lazio are top on 36 points. Roma are three behind.",
    "home_form": {"team": "SS Lazio", "comment": "Unbeaten in five."},
    "away_form": {"team": "AS Roma", "comment": "Mixed, with two European draws."},
    "key_stats": [
        {"label": "Lazio points", "value": "36", "source_path": "home.table.points"},
        {"label": "Roma points", "value": "33", "source_path": "away.table.points"},
        {"label": "Roma derby wins", "value": "4", "source_path": "head_to_head.away_team.wins"},
    ],
    "prediction": "draw",
    "confidence": "low",
    "reasoning": "Lazio's league form against Roma's derby record.",
}


def test_valid_brief_parses():
    assert MatchBrief.model_validate(VALID).prediction == "draw"


def test_unknown_prediction_rejected():
    with pytest.raises(ValidationError):
        MatchBrief.model_validate({**VALID, "prediction": "roma_by_a_mile"})


def test_too_few_key_stats_rejected():
    with pytest.raises(ValidationError):
        MatchBrief.model_validate({**VALID, "key_stats": VALID["key_stats"][:2]})


def test_cost_usd():
    # 1M input + 1M output at the default Haiku 5.5 rates = 0.10 + 0.50
    assert cost_usd(1_000_000, 1_000_000) == pytest.approx(0.60)
