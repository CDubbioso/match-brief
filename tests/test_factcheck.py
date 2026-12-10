from src.factcheck import check_form, check_key_stats, check_numbers, resolve

CONTEXT = {
    "match_id": 1,
    "home": {
        "name": "Home FC",
        "table": {"position": 1, "points": 36},
        "last5": [{"score": "2-1", "result": "W"}, {"score": "1-1", "result": "D"}],
    },
    "away": {
        "name": "Away FC",
        "table": {"position": 2, "points": 33},
        "last5": [{"score": "0-1", "result": "L"}, {"score": "3-0", "result": "W"}],
    },
    "head_to_head": {"matches": 5, "away_team": {"name": "Away FC", "wins": 4}},
}

BRIEF = {
    "headline": "Top meets second",
    "summary": "Home FC have 36 points, Away FC have 33. Away won four of five meetings.",
    "reasoning": "Close.",
    "home_form": {"last5": "WD", "comment": "Solid."},
    "away_form": {"last5": "LW", "comment": "Mixed."},
    "key_stats": [{"label": "Home points", "value": "36", "source_path": "home.table.points"}],
}


def test_resolve_list_index():
    assert resolve(CONTEXT, "away.last5.1.score") == "3-0"


def test_clean_brief_passes_all_checks():
    assert check_key_stats(CONTEXT, BRIEF) == []
    assert check_form(CONTEXT, BRIEF) == []
    assert check_numbers(CONTEXT, BRIEF) == []


def test_wrong_key_stat_value_caught():
    bad = {**BRIEF, "key_stats": [{"label": "x", "value": "40", "source_path": "home.table.points"}]}
    assert len(check_key_stats(CONTEXT, bad)) == 1


def test_missing_path_caught():
    bad = {**BRIEF, "key_stats": [{"label": "x", "value": "1", "source_path": "home.table.nope"}]}
    assert "does not exist" in check_key_stats(CONTEXT, bad)[0]


def test_wrong_form_string_caught():
    bad = {**BRIEF, "home_form": {"last5": "DW", "comment": ""}}
    assert len(check_form(CONTEXT, bad)) == 1


def test_ordinal_and_extra_words_accepted():
    ok = {**BRIEF, "key_stats": [
        {"label": "pos", "value": "1st", "source_path": "home.table.position"},
        {"label": "score", "value": "3-0 win at home", "source_path": "away.last5.1.score"},
    ]}
    assert check_key_stats(CONTEXT, ok) == []


def test_path_to_list_is_unverifiable():
    bad = {**BRIEF, "key_stats": [{"label": "wins", "value": "1", "source_path": "home.last5"}]}
    assert "unverifiable" in check_key_stats(CONTEXT, bad)[0]


def test_years_from_dates_allowed():
    ctx = {**CONTEXT, "kickoff_utc": "2026-12-13T11:30:00Z"}
    assert check_numbers(ctx, {**BRIEF, "summary": "The 2026 derby."}) == []


def test_invented_number_word_caught():
    bad = {**BRIEF, "summary": "Home FC won seven in a row."}
    assert check_numbers(CONTEXT, bad)[0].startswith("number 7 is not in the context")


def test_kickoff_time_allowed():
    ctx = {**CONTEXT, "kickoff_utc": "2026-12-12T17:30:00Z"}
    assert check_numbers(ctx, {**BRIEF, "summary": "Kick-off is at 17:30 UTC."}) == []


def test_kickoff_hour_and_minute_not_allowed_elsewhere():
    ctx = {**CONTEXT, "kickoff_utc": "2026-12-12T17:30:00Z"}
    assert len(check_numbers(ctx, {**BRIEF, "summary": "Home FC scored 17 goals, not 30."})) == 2
    assert check_numbers(ctx, {**BRIEF, "summary": "Kick-off is at 18:45 UTC."})
