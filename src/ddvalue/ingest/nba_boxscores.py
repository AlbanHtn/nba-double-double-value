"""Ingestion des box scores joueur et équipe depuis nba_api.

On utilise `LeagueGameLog`, qui renvoie une saison entière en un appel :
3 saisons x 2 modes (joueur / équipe) = 6 requêtes. Aucune raison d'itérer
match par match à ce stade.

Limite connue : dans ce endpoint, MIN est arrondi à la minute entière. Suffisant
pour un diagnostic de dépendance ; le module `minutes` de production repassera
sur BoxScoreTraditional pour du MM:SS si la précision devient limitante.
"""

from __future__ import annotations

import logging
import time

import pandas as pd

from .. import config

log = logging.getLogger(__name__)

PLAYER_COLS = {
    "SEASON_ID": None, "PLAYER_ID": "player_id", "PLAYER_NAME": "player_name",
    "TEAM_ID": "team_id", "TEAM_ABBREVIATION": "team_abbr", "GAME_ID": "game_id",
    "GAME_DATE": "game_date", "MATCHUP": None, "WL": "wl", "MIN": "minutes",
    "FGM": "fgm", "FGA": "fga", "FG3M": "fg3m", "FG3A": "fg3a",
    "FTM": "ftm", "FTA": "fta", "OREB": "oreb", "DREB": "dreb", "REB": "reb",
    "AST": "ast", "STL": "stl", "BLK": "blk", "TOV": "tov", "PF": "pf",
    "PTS": "pts", "PLUS_MINUS": "plus_minus",
}

TEAM_COLS = {
    "TEAM_ID": "team_id", "TEAM_ABBREVIATION": "team_abbr", "GAME_ID": "game_id",
    "GAME_DATE": "game_date", "MATCHUP": None, "WL": "wl", "MIN": "minutes",
    "FGM": "fgm", "FGA": "fga", "FTA": "fta", "OREB": "oreb", "DREB": "dreb",
    "REB": "reb", "AST": "ast", "TOV": "tov", "PTS": "pts",
    "PLUS_MINUS": "plus_minus",
}


def _parse_minutes(value) -> float:
    """MIN peut arriver en int, float, ou 'MM:SS' selon l'endpoint."""
    if pd.isna(value):
        return 0.0
    if isinstance(value, str) and ":" in value:
        mm, ss = value.split(":")[:2]
        return float(mm) + float(ss) / 60.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _parse_matchup(matchup: str) -> tuple[str | None, bool | None]:
    """'LAL vs. BOS' -> ('BOS', True) ; 'LAL @ BOS' -> ('BOS', False)."""
    if not isinstance(matchup, str):
        return None, None
    if " vs. " in matchup:
        return matchup.split(" vs. ")[-1].strip(), True
    if " @ " in matchup:
        return matchup.split(" @ ")[-1].strip(), False
    return None, None


def _fetch(season: str, season_type: str, mode: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import leaguegamelog

    last_err: Exception | None = None
    for attempt in range(1, config.NBA_RETRIES + 1):
        try:
            resp = leaguegamelog.LeagueGameLog(
                league_id=config.LEAGUE_ID,         # '10' WNBA, '00' NBA
                season=season,
                season_type_all_star=season_type,
                player_or_team_abbreviation=mode,   # 'P' joueur, 'T' équipe
                timeout=config.NBA_TIMEOUT,
            )
            df = resp.get_data_frames()[0]
            log.info("%s / %s / mode=%s : %d lignes", season, season_type, mode, len(df))
            return df
        except Exception as exc:  # réseau, throttling, 5xx
            last_err = exc
            wait = config.NBA_SLEEP * (2 ** (attempt - 1))
            log.warning("échec (%s), nouvelle tentative dans %.0fs", exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"nba_api injoignable pour {season}/{mode}") from last_err


def _normalise(df: pd.DataFrame, mapping: dict, season: str,
               season_code: str) -> pd.DataFrame:
    keep = {src: dst for src, dst in mapping.items() if dst}
    out = df[[c for c in keep if c in df.columns]].rename(columns=keep).copy()

    opp, home = zip(*df["MATCHUP"].map(_parse_matchup))
    out["opp_abbr"] = list(opp)
    out["is_home"] = list(home)

    out["minutes"] = df["MIN"].map(_parse_minutes)
    out["game_date"] = pd.to_datetime(df["GAME_DATE"]).dt.date
    out["season"] = season
    out["season_type"] = season_code
    out["game_id"] = out["game_id"].astype(str)

    int_cols = [c for c in out.columns
                if c in {"pts", "reb", "oreb", "dreb", "ast", "stl", "blk",
                         "tov", "pf", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta"}]
    for c in int_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)

    return out


def ingest_season(con, season: str, season_code: str, season_type: str) -> dict:
    counts = {}
    from ..db import upsert

    raw_p = _fetch(season, season_type, "P")
    if raw_p.empty:          # saison déclarée mais pas encore commencée
        return {"player_game": 0, "team_game": 0}
    players = _normalise(raw_p, PLAYER_COLS, season, season_code)
    counts["player_game"] = upsert(con, "player_game", players, ["game_id", "player_id"])

    time.sleep(config.NBA_SLEEP)

    raw_t = _fetch(season, season_type, "T")
    teams = _normalise(raw_t, TEAM_COLS, season, season_code)
    counts["team_game"] = upsert(con, "team_game", teams, ["game_id", "team_id"])

    return counts
