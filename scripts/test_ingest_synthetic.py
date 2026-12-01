"""Ingestion d'une saison encore vide (`ingest.nba_boxscores.ingest_season`).

Une question : une saison présente dans `SEASONS` mais sans aucun match joué
(2026-27 avant le soir d'ouverture) doit-elle passer sans erreur et sans rien
écrire ? Sans cela, `run_ingest.py` — donc la routine du matin — échoue chaque
jour jusqu'au premier match.

Aucun accès réseau : `_fetch` est remplacé par une réponse vide de nba_api.
"""

import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.ingest import nba_boxscores as NB


def check(label, cond):
    status = "OK" if cond else "FAIL"
    print(f"  [{status}] {label}")
    assert cond, label


def main() -> None:
    print("\n### Saison sans aucun match")
    con = duckdb.connect()
    con.execute(config.SCHEMA_PATH.read_text(encoding="utf-8"))
    appels = []

    def fetch_vide(season, season_type, mode):
        appels.append(mode)
        return pd.DataFrame(columns=["MATCHUP", "MIN", "GAME_DATE"])

    vrai = NB._fetch
    NB._fetch = fetch_vide
    try:
        counts = NB.ingest_season(con, "2026-27", "RS", "Regular Season")
    finally:
        NB._fetch = vrai
    check(f"aucune erreur, rien d'écrit ({counts})",
          counts == {"player_game": 0, "team_game": 0})
    check("les deux tables restent vides",
          con.execute("SELECT COUNT(*) FROM player_game").fetchone()[0] == 0
          and con.execute("SELECT COUNT(*) FROM team_game").fetchone()[0] == 0)
    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
