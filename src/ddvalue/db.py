"""Couche d'accès DuckDB."""

from __future__ import annotations

import time

import duckdb
import pandas as pd

from . import config


def connect(read_only: bool = False, retries: int = 5,
           retry_wait_s: float = 3.0) -> duckdb.DuckDBPyConnection:
    """Ouvre la base, en retentant si le fichier est momentanément verrouillé
    par un autre processus.

    DuckDB n'autorise qu'UN SEUL processus à la fois sur le fichier (même en
    lecture seule si un autre a une connexion en écriture) — sans retry, deux
    tâches planifiées qui se déclenchent à quelques secondes d'écart (ex :
    un rattrapage après une machine éteinte/en veille, où plusieurs tâches en
    retard se lancent presque ensemble) se font concurrence et l'une des deux
    plante. Repéré le 10/08/2026 : `DDValue-Gabarit` a planté ainsi pendant
    que `DDValue-Matin` tenait encore la base ouverte.
    """
    derniere_erreur: Exception | None = None
    for tentative in range(retries):
        try:
            return duckdb.connect(str(config.DB_PATH), read_only=read_only)
        except duckdb.IOException as e:
            derniere_erreur = e
            if tentative < retries - 1:
                time.sleep(retry_wait_s)
    raise derniere_erreur


def init_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(config.SCHEMA_PATH.read_text(encoding="utf-8"))


def upsert(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame,
           keys: list[str]) -> int:
    """Insertion idempotente : on supprime les clés présentes puis on insère.

    Volontairement simple — l'ingestion est rejouable sans effet de bord, ce qui
    évite les doublons silencieux quand on relance après une coupure réseau.
    """
    if df.empty:
        return 0
    cols = [c for c in df.columns]
    con.register("_incoming", df)
    cond = " AND ".join(f"t.{k} = i.{k}" for k in keys)
    con.execute(
        f"DELETE FROM {table} t WHERE EXISTS "
        f"(SELECT 1 FROM _incoming i WHERE {cond})"
    )
    con.execute(f"INSERT INTO {table} ({', '.join(cols)}) SELECT {', '.join(cols)} FROM _incoming")
    con.unregister("_incoming")
    return len(df)


def load_player_games(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Échantillon de travail de l'Expérience 0."""
    return con.execute(
        f"""
        WITH flagged AS (
            SELECT * FROM player_game_flags
            WHERE season_type = 'RS'
              AND minutes >= {config.MIN_MINUTES}
        ),
        counted AS (
            SELECT player_id, season, COUNT(*) AS n_games
            FROM flagged GROUP BY 1, 2
        )
        SELECT f.*
        FROM flagged f
        JOIN counted c USING (player_id, season)
        WHERE c.n_games >= {config.MIN_GAMES_PLAYER_SEASON}
        ORDER BY f.player_id, f.game_date, f.game_id
        """
    ).df()
