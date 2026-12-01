"""Projection historique d'un joueur à X minutes (diagnostic, DECISIONS 2026-10-11).

    DDVALUE_LEAGUE=nba python scripts/run_reference_project.py "Sabonis" 32 --saison 2025-26
    DDVALUE_LEAGUE=nba python scripts/run_reference_project.py "Jokic" 34 --saison 2025-26 --sigma 6.5

`--sigma` : écart-type des minutes de l'algo (colonne `sigma` de la liste
pré-match) ; active `dd_distrib`, la seule référence comparable à
P(DD | joue). Lit `config.REFERENCE_DB_PATH` (`run_reference_fetch.py`).
N'écarte ni ne déclenche aucun pari.
"""

import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.analysis import reference as RF


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = sys.argv[1:]
    if len(args) < 2:
        raise SystemExit(__doc__)
    joueur, minutes = args[0], float(args[1])
    opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d
    saison = opt("--saison", config.REFERENCE_SEASONS[-1])
    sigma = float(opt("--sigma")) if opt("--sigma") else None

    con = duckdb.connect(str(config.REFERENCE_DB_PATH), read_only=True)
    gl = con.execute("SELECT season, player_id, player_name, game_id, minutes, "
                     "pts, reb, ast, stl, blk FROM player_game "
                     "WHERE season_type = 'RS'").df()
    con.close()
    nom, tab, alertes = RF.projeter(gl, joueur, minutes, saison, sigma=sigma)

    pct = [c for c in tab if c.startswith("dd_")]
    tab[pct] = tab[pct] * 100
    cols = ["gp", "min_moy", "pts@min", "reb@min", "ast@min", "n_fenetre",
            "dd_saison", "dd_fenetre", "dd_logit"] + (["dd_distrib"] if sigma else [])
    print(f"\n{nom} — {minutes:g} min ({config.LEAGUE}, saison {saison}"
          + (f", σ = {sigma:g} min" if sigma else "") + ")\n")
    print(tab[cols].astype(float).round(1).to_string())
    print("\nDD% : fenêtre et logit à minutes RÉALISÉES, non comparables directement ;"
          + (" dd_distrib pondéré par N(minutes, σ), comparable à P(DD | joue)." if sigma
             else " passer --sigma pour la référence comparable à l'algo."))
    print("DD officiel (avec STL/BLK) : écart négligeable mesuré le 11/10/2026.")
    for a in alertes:
        print(f"⚠ {a}")


if __name__ == "__main__":
    main()
