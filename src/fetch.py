"""Fetch match data from football-data.org (v4) with an on-disk cache.

Free tier: 10 requests/minute, token in the X-Auth-Token header.
Every response is cached as JSON so reruns (and evals) are free and reproducible.

Usage:
    python -m src.fetch upcoming SA          # list next matches in Serie A
    python -m src.fetch context 123456       # build the context for one match
    python -m src.fetch rebuild              # rebuild all eval-set contexts from the cache
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://api.football-data.org/v4"
CACHE_DIR = Path("data/cache")
CONTEXT_DIR = Path("data/contexts")
MIN_SECONDS_BETWEEN_CALLS = 6.5  # stays under 10 calls/minute


class FootballDataClient:
    def __init__(self, token: str | None = None, cache_dir: Path = CACHE_DIR):
        self.token = token or os.environ.get("FOOTBALL_DATA_TOKEN")
        if not self.token:
            raise RuntimeError("Set FOOTBALL_DATA_TOKEN in your .env file")
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_call = 0.0

    def _cache_path(self, path: str, params: dict | None) -> Path:
        key = path + json.dumps(params or {}, sort_keys=True)
        digest = hashlib.sha1(key.encode()).hexdigest()[:16]
        safe = path.strip("/").replace("/", "_")
        return self.cache_dir / f"{safe}_{digest}.json"

    def get(self, path: str, params: dict | None = None, use_cache: bool = True) -> dict:
        cache_file = self._cache_path(path, params)
        if use_cache and cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)

        resp = requests.get(
            f"{BASE_URL}{path}",
            headers={"X-Auth-Token": self.token},
            params=params,
            timeout=20,
        )
        self._last_call = time.time()

        if resp.status_code == 429:
            time.sleep(60)
            return self.get(path, params, use_cache)
        resp.raise_for_status()

        data = resp.json()
        cache_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return data

    # --- endpoints -------------------------------------------------------

    def upcoming_matches(self, competition: str) -> list[dict]:
        # Not cached: the schedule changes.
        data = self.get(f"/competitions/{competition}/matches", {"status": "SCHEDULED"}, use_cache=False)
        return data.get("matches", [])

    def match(self, match_id: int) -> dict:
        return self.get(f"/matches/{match_id}")

    def team_form(self, team_id: int, limit: int = 5) -> list[dict]:
        data = self.get(f"/teams/{team_id}/matches", {"status": "FINISHED", "limit": limit})
        return data.get("matches", [])[-limit:]

    def standings(self, competition: str) -> dict:
        return self.get(f"/competitions/{competition}/standings")

    def head_to_head(self, match_id: int, limit: int = 5) -> dict:
        return self.get(f"/matches/{match_id}/head2head", {"limit": limit})


def _result_for(team_id: int, m: dict) -> str:
    """W/D/L from the perspective of team_id."""
    home, away = m["homeTeam"]["id"], m["awayTeam"]["id"]
    ft = m["score"]["fullTime"]
    hg, ag = ft["home"], ft["away"]
    if hg is None or ag is None:
        return "?"
    if hg == ag:
        return "D"
    won = (team_id == home and hg > ag) or (team_id == away and ag > hg)
    return "W" if won else "L"


def _compact_form(team_id: int, matches: list[dict]) -> list[dict]:
    """Last matches seen from team_id's side: score is always own goals - opponent goals."""
    form = []
    for m in matches:
        is_home = m["homeTeam"]["id"] == team_id
        ft = m["score"]["fullTime"]
        own, opp = (ft["home"], ft["away"]) if is_home else (ft["away"], ft["home"])
        form.append(
            {
                "date": m["utcDate"][:10],
                "competition": m.get("competition", {}).get("name", "?"),
                "opponent": m["awayTeam"]["name"] if is_home else m["homeTeam"]["name"],
                "venue": "home" if is_home else "away",
                "score": f"{own}-{opp}",
                "result": _result_for(team_id, m),
            }
        )
    return form


H2H_NOTE = (
    "home_team and away_team are the two teams of THIS fixture, not who played at home in past "
    "meetings. Each meeting lists the side that played at home first."
)


def _head_to_head_summary(home_id: int, h2h: dict, home_name: str = "home", away_name: str = "away") -> dict:
    """Count W/D/L ourselves (the API's 'aggregates' block is not reliable), with team names
    next to the counts so 'home win' can't be confused with 'win by the team playing at home'."""
    finished = [m for m in h2h.get("matches", []) if m.get("status") == "FINISHED"]
    results = [_result_for(home_id, m) for m in finished]
    return {
        "note": H2H_NOTE,
        "matches": len(finished),
        "home_team": {"name": home_name, "wins": results.count("W")},
        "away_team": {"name": away_name, "wins": results.count("L")},
        "draws": results.count("D"),
        "total_goals": sum(
            (m["score"]["fullTime"]["home"] or 0) + (m["score"]["fullTime"]["away"] or 0) for m in finished
        ),
        "meetings": [
            {
                "date": m["utcDate"][:10],
                "fixture": f'{m["homeTeam"]["name"]} {m["score"]["fullTime"]["home"]}-'
                f'{m["score"]["fullTime"]["away"]} {m["awayTeam"]["name"]}',
            }
            for m in finished
        ],
    }


def _table_row(standings: dict, team_id: int) -> dict | None:
    for table in standings.get("standings", []):
        if table.get("type") != "TOTAL":
            continue
        for row in table["table"]:
            if row["team"]["id"] == team_id:
                return {
                    "position": row["position"],
                    "points": row["points"],
                    "played": row["playedGames"],
                    "won": row["won"],
                    "draw": row["draw"],
                    "lost": row["lost"],
                    "goals_for": row["goalsFor"],
                    "goals_against": row["goalsAgainst"],
                }
    return None


def _form_summary(last5: list[dict]) -> dict:
    """Derived numbers computed in code, so the LLM never has to count or add."""
    results = [m["result"] for m in last5]
    return {
        "form": "".join(results),
        "wins": results.count("W"),
        "draws": results.count("D"),
        "losses": results.count("L"),
        "points": 3 * results.count("W") + results.count("D"),
    }


def _team(client: FootballDataClient, team: dict, table: dict) -> dict:
    row = _table_row(table, team["id"])
    if row:
        row["goal_difference"] = row["goals_for"] - row["goals_against"]
    last5 = _compact_form(team["id"], client.team_form(team["id"]))
    return {"name": team["name"], "table": row, "last5": last5, "last5_summary": _form_summary(last5)}


def build_context(client: FootballDataClient, match_id: int) -> dict:
    """Everything the LLM is allowed to use. The fact-checker compares against this."""
    m = client.match(match_id)
    comp = m["competition"]["code"]
    home, away = m["homeTeam"], m["awayTeam"]
    table = client.standings(comp)
    h2h = client.head_to_head(match_id)

    context = {
        "match_id": match_id,
        "competition": m["competition"]["name"],
        "kickoff_utc": m["utcDate"],
        "home": _team(client, home, table),
        "away": _team(client, away, table),
        "head_to_head": _head_to_head_summary(home["id"], h2h, home["name"], away["name"]),
    }
    if context["home"]["table"] and context["away"]["table"]:
        context["points_gap"] = abs(context["home"]["table"]["points"] - context["away"]["table"]["points"])

    CONTEXT_DIR.mkdir(parents=True, exist_ok=True)
    out = CONTEXT_DIR / f"{match_id}.json"
    out.write_text(json.dumps(context, indent=2, ensure_ascii=False), encoding="utf-8")
    return context


def main(argv: list[str]) -> None:
    if len(argv) == 2 and argv[1] == "rebuild":
        # rebuild every context in the eval set from the API cache (no API calls if cached)
        client = FootballDataClient()
        ids = json.loads(Path("data/eval_set.json").read_text())["match_ids"]
        for match_id in ids:
            build_context(client, match_id)
        print(f"rebuilt {len(ids)} contexts")
        return
    if len(argv) < 3 or argv[1] not in {"upcoming", "context"}:
        print(__doc__)
        sys.exit(1)

    client = FootballDataClient()
    if argv[1] == "upcoming":
        for m in client.upcoming_matches(argv[2])[:10]:
            print(f'{m["id"]:>8}  {m["utcDate"][:16]}  {m["homeTeam"]["name"]} vs {m["awayTeam"]["name"]}')
    else:
        ctx = build_context(client, int(argv[2]))
        print(json.dumps(ctx, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv)
