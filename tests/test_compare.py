from src.brief import _ordinal, template_text
from src.compare import _strip_citations
from src.factcheck import check_numbers


def _team(name, pos, pts, results, last_score, venue, opp):
    last5 = [{"result": r, "score": "1-1", "venue": "home", "opponent": "X"} for r in results[:-1]]
    last5.append({"result": results[-1], "score": last_score, "venue": venue, "opponent": opp})
    return {
        "name": name,
        "table": {"position": pos, "points": pts},
        "last5": last5,
        "last5_summary": {"form": results, "wins": results.count("W"), "draws": results.count("D"),
                          "losses": results.count("L"), "points": 3 * results.count("W") + results.count("D")},
    }


CONTEXT = {
    "match_id": 1,
    "competition": "Serie A",
    "points_gap": 3,
    "home": _team("Lazio", 1, 36, "WDWWD", "2-2", "home", "Atalanta"),
    "away": _team("Roma", 2, 33, "WDWLD", "0-0", "home", "Sporting"),
    "head_to_head": {"matches": 5, "home_team": {"name": "Lazio", "wins": 0}, "draws": 1,
                     "away_team": {"name": "Roma", "wins": 4}},
}


def test_ordinals():
    assert [_ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22)] == ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd"]


def test_template_text_states_context_facts():
    t = template_text(CONTEXT)
    assert "Lazio (1st, 36 points) host Roma (2nd, 33 points)" in t["summary"]
    assert "a gap of 3 points" in t["summary"]
    assert "Roma won 4" in t["summary"]
    assert "11 points from their last five (WDWWD: 3 wins, 2 draws, 0 defeats)" in t["home_comment"]
    assert "a draw, 2-2 at home to Atalanta" in t["home_comment"]


def test_template_text_without_head_to_head():
    ctx = {**CONTEXT, "head_to_head": {"matches": 0, "home_team": {"name": "Lazio", "wins": 0}, "draws": 0,
                                       "away_team": {"name": "Roma", "wins": 0}}}
    assert "no recent meetings" in template_text(ctx)["summary"]


def test_template_numbers_pass_the_checker():
    t = template_text(CONTEXT)
    brief = {"headline": "", "summary": t["summary"], "reasoning": "",
             "home_form": {"comment": t["home_comment"]}, "away_form": {"comment": t["away_comment"]}}
    # 11 form points is derived and present in last5_summary, so nothing should be flagged
    assert check_numbers(CONTEXT, brief) == []


def test_strip_citations():
    brief = {"headline": "Top v second [home.table.position]", "summary": "Lazio lead [a, b]. Roma chase [c].",
             "reasoning": "Close [points_gap].", "home_form": {"comment": "Good [x]."}, "away_form": {"comment": "Ok [y]."}}
    out = _strip_citations(brief)
    assert out["summary"] == "Lazio lead. Roma chase."
    assert out["headline"] == "Top v second"


def test_template_text_without_recent_results():
    empty = {**CONTEXT["home"], "last5": [], "last5_summary": {"form": "", "wins": 0, "draws": 0, "losses": 0, "points": 0}}
    assert "no recent results for Lazio" in template_text({**CONTEXT, "home": empty})["home_comment"]


def test_template_text_with_missing_last_score():
    team = {**CONTEXT["home"], "last5": [{"result": "?", "score": "None-None", "venue": "home", "opponent": "X"}]}
    assert "None" not in template_text({**CONTEXT, "home": team})["home_comment"]
