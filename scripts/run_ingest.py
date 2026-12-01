"""Ingestion des 3 saisons. Rejouable sans doublon."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.ingest import nba_boxscores

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")


def main() -> None:
    con = db.connect()
    db.init_schema(con)
    for season in config.SEASONS:
        for code, label in config.SEASON_TYPES.items():
            counts = nba_boxscores.ingest_season(con, season, code, label)
            logging.info("%s %s -> %s", season, code, counts)
    n = con.execute("SELECT COUNT(*) FROM player_game").fetchone()[0]
    logging.info("total player_game : %d lignes", n)
    con.close()


if __name__ == "__main__":
    main()
