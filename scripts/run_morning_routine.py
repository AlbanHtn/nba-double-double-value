"""Routine du matin, pensée pour une tâche planifiée : ingestion + rattrapage
des bilans en attente.

    python scripts/run_morning_routine.py

1. `run_ingest.py` — récupère les box scores des matchs joués depuis la
   dernière fois.
2. Pour CHAQUE soirée présente dans `slate_prediction` sans bilan
   (`bilan_at IS NULL`) et dont le box score est maintenant en base, lance
   `run_slate_bilan.py` pour cette date. Pas juste "hier" : si la tâche a
   raté un jour (poste éteint, panne réseau...), elle rattrape tout ce qui
   est en retard au lancement suivant, sans intervention.

Conçu pour tourner sans supervision (Planificateur de tâches Windows) :
n'importe quelle erreur d'une étape n'interrompt pas les autres, tout est
journalisé plutôt que simplement affiché.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db

SCRIPTS_DIR = Path(__file__).resolve().parent


def lancer(script: str, *args: str) -> bool:
    print(f"--- {script} {' '.join(args)} ---")
    r = subprocess.run([sys.executable, str(SCRIPTS_DIR / script), *args],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout)
    if r.returncode != 0:
        print(f"ÉCHEC ({r.returncode}) :\n{r.stderr}", file=sys.stderr)
    return r.returncode == 0


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    print(f"=== routine du matin — {pd.Timestamp.now():%Y-%m-%d %H:%M} ===")
    lancer("run_ingest.py")

    con = db.connect(read_only=True)
    en_attente = con.execute(
        "SELECT DISTINCT slate_date FROM slate_prediction WHERE bilan_at IS NULL "
        "ORDER BY slate_date").df()
    dates_jouees = set()
    if not en_attente.empty:
        jouees = con.execute(
            "SELECT DISTINCT game_date FROM player_game WHERE season_type = 'RS'").df()
        dates_jouees = set(pd.to_datetime(jouees["game_date"]).dt.date)
    con.close()

    a_traiter = [pd.Timestamp(d) for d in en_attente["slate_date"]
                if pd.Timestamp(d).date() in dates_jouees] if not en_attente.empty else []

    if not a_traiter:
        print("Aucun bilan en attente avec box score disponible.")
    for date in a_traiter:
        lancer("run_slate_bilan.py", date.strftime("%Y-%m-%d"))

    print(f"=== fin — {pd.Timestamp.now():%Y-%m-%d %H:%M} ===")


if __name__ == "__main__":
    main()
