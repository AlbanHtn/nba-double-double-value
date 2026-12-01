"""Expérience 0 : mesure de la dépendance et kill-switch."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.analysis import exp0_dependence as exp0

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")


def main() -> None:
    con = db.connect(read_only=True)
    games = db.load_player_games(con)
    con.close()
    if games.empty:
        raise SystemExit("Base vide — lancer scripts/run_ingest.py d'abord.")

    res = exp0.run(games)
    txt = exp0.report(res)
    print(txt)

    out = config.REPORTS_DIR
    (out / "exp0_report.txt").write_text(txt, encoding="utf-8")
    for name in ("gaps", "segments", "calibration", "residual_corr", "priors", "summary"):
        res[name].to_csv(out / f"exp0_{name}.csv", index=False)
    (out / "exp0_verdict.json").write_text(
        json.dumps(res["verdict"], indent=2), encoding="utf-8"
    )
    logging.info("rapports écrits dans %s", out)


if __name__ == "__main__":
    main()
