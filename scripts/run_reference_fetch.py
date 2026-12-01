"""Collecte de la base de référence historique (diagnostic, DECISIONS 2026-10-11).

    DDVALUE_LEAGUE=nba  python scripts/run_reference_fetch.py
    DDVALUE_LEAGUE=wnba python scripts/run_reference_fetch.py
    DDVALUE_LEAGUE=nba  python scripts/run_reference_fetch.py --force 2025-26
    DDVALUE_LEAGUE=nba  python scripts/run_reference_fetch.py --presaison

Saisons `config.REFERENCE_SEASONS`, saison régulière, vers
`config.REFERENCE_DB_PATH` — base SÉPARÉE de la production : `ddvalue.duckdb`
est lu en entier par le modèle, l'historique y changerait ses priors.
Réutilise `ingest.nba_boxscores.ingest_season` (même endpoint LeagueGameLog,
déjà validé) : une saison déjà présente est sautée, sauf `--force <saison>`.
`--presaison` : présaison de la saison en cours (`config.SEASONS[-1]`),
`season_type` 'PRE', toujours rafraîchie ; lecture personnelle uniquement,
aucun lecteur du modèle ni du comparateur ne la voit (filtre 'RS').
stats.nba.com bloque souvent les IP de centres de données : à lancer en local.
"""

import sys
import time
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.ingest import nba_boxscores


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = sys.argv[1:]
    force = set(args[args.index("--force") + 1:]) if "--force" in args else set()

    con = duckdb.connect(str(config.REFERENCE_DB_PATH))
    con.execute(config.SCHEMA_PATH.read_text(encoding="utf-8"))
    deja = {r[0] for r in con.execute(
        "SELECT DISTINCT season FROM player_game WHERE season_type = 'RS'").fetchall()}
    if "--presaison" in args:
        code, libelle = config.REFERENCE_PRESEASON
        n = nba_boxscores.ingest_season(con, config.SEASONS[-1], code, libelle)
        print(f"{config.SEASONS[-1]} présaison : {n}")
        con.close()
        return
    for saison in config.REFERENCE_SEASONS:
        if saison in deja and saison not in force:
            print(f"{saison} : déjà en base, sautée")
            continue
        t0 = time.time()
        n = nba_boxscores.ingest_season(con, saison, "RS", "Regular Season")
        print(f"{saison} : {n} ({time.time() - t0:.0f} s)", flush=True)
        time.sleep(config.NBA_SLEEP)
    total = con.execute("SELECT COUNT(*) FROM player_game").fetchone()[0]
    con.close()
    print(f"total player_game : {total} lignes -> {config.REFERENCE_DB_PATH}")


if __name__ == "__main__":
    main()
