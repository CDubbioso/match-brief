from src.fetch import _compact_form, _form_summary, _head_to_head_summary, _result_for


def test_form_summary_counts_and_points():
    last5 = [{"result": r} for r in "WDWLW"]
    assert _form_summary(last5) == {"form": "WDWLW", "wins": 3, "draws": 1, "losses": 1, "points": 10}


def _m(home_id, away_id, hg, ag):
    return {
        "utcDate": "2026-12-01T19:45:00Z",
        "homeTeam": {"id": home_id, "name": f"Team {home_id}"},
        "awayTeam": {"id": away_id, "name": f"Team {away_id}"},
        "score": {"fullTime": {"home": hg, "away": ag}},
    }


def test_result_home_win():
    assert _result_for(1, _m(1, 2, 2, 0)) == "W"


def test_result_away_win():
    assert _result_for(2, _m(1, 2, 0, 3)) == "W"


def test_result_draw():
    assert _result_for(1, _m(1, 2, 1, 1)) == "D"


def test_result_loss():
    assert _result_for(1, _m(1, 2, 0, 1)) == "L"


def test_compact_form_away_score_is_from_team_perspective():
    form = _compact_form(2, [_m(1, 2, 1, 2)])
    assert form[0]["opponent"] == "Team 1"
    assert form[0]["venue"] == "away"
    assert form[0]["score"] == "2-1"
    assert form[0]["result"] == "W"


def test_head_to_head_counts_from_home_team_view():
    finished = [
        {**_m(1, 2, 2, 0), "status": "FINISHED"},  # team 1 wins at home
        {**_m(2, 1, 1, 1), "status": "FINISHED"},  # draw
        {**_m(2, 1, 3, 1), "status": "FINISHED"},  # team 2 wins at home
        {**_m(1, 2, 0, 0), "status": "SCHEDULED"},  # ignored
    ]
    s = _head_to_head_summary(1, {"matches": finished})
    assert s["matches"] == 3
    assert (s["home_team"]["wins"], s["draws"], s["away_team"]["wins"]) == (1, 1, 1)
    assert "THIS fixture" in s["note"]
    assert s["total_goals"] == 8
