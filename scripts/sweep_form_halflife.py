"""Balayage RMSE : quelle demi-vie (matchs D'ÉQUIPE) pour les MINUTES ?

Preuve à l'appui de `config.FORM_HALF_LIFE_SHORT`/`FORM_SHORT_WEIGHT`/
`FORM_PRIOR_WEIGHT_GAMES` (06/08/2026) — cf. `docs/JOURNAL.md`, 2026-08-06.
Compare l'ancien mécanisme (`walk_forward_baseline`, matchs joués) à
plusieurs configurations du nouveau (`recency.weighted_sums`, calendrier
d'équipe), mono-palier et deux paliers.

Résultat retenu : mono-palier bat systématiquement les mélanges à deux
paliers testés, minimum net autour d'une demi-vie de 1,5-2 matchs d'équipe.
Une seule saison de test (2025) — pas une validation croisée formelle.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db, recency as RC
from ddvalue.minutes import rotation as ROT
from ddvalue.possessions import pace as PACE


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main() -> None:
    con = db.connect(read_only=True)
    pg = con.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    tg = con.execute("SELECT * FROM team_game WHERE season_type = 'RS'").df()
    con.close()
    pg["game_date"] = pd.to_datetime(pg["game_date"])
    tg["game_date"] = pd.to_datetime(tg["game_date"])

    test_season = config.MINUTES_TEST_SEASON

    old = ROT.walk_forward_baseline(pg, test_season)
    old = old[old["n_prev"] > 0]
    print(f"n={len(old)} lignes évaluées (au moins 1 match antérieur cette saison)")
    print(f"ANCIEN (matchs joués, half_life={config.MINUTES_HALF_LIFE_GAMES}) "
          f"RMSE = {rmse(old['minutes'], old['baseline_minutes']):.4f}")
    print()

    # Nouveau mécanisme, mode "backtest" : on ne passe QUE les lignes de la
    # saison de test (comme predict_pregame_baseline le fait pour "courant")
    # -- team_game_idx est remis à zéro chaque saison, mélanger avec d'autres
    # saisons dans le même groupe fausserait les écarts.
    prior_map, league_prior = ROT._season_prior_map(pg, test_season, 8.0)

    cur = pg[(pg["minutes"] > 0) & (pg["season"] == test_season)].copy()
    tgi = PACE.team_game_index(tg)
    cur = cur.merge(tgi[["team_id", "season", "game_id", "team_game_idx"]],
                    on=["team_id", "season", "game_id"], how="inner")
    cur["_grp"] = cur["player_id"].astype(str) + "_" + cur["team_id"].astype(str)

    def evaluer(half_life_short, half_life_long, w_short, prior_weight_games=6.0):
        ws = RC.weighted_sums(cur, ["minutes"], "team_game_idx", "_grp",
                              half_life_short, half_life_long, w_short)
        mask = ws["_n"] > 0
        courant = np.divide(ws["minutes"], ws["_w"],
                            out=np.full_like(ws["minutes"], np.nan), where=ws["_w"] > 0)
        n = ws["_n"]
        w = n / (n + prior_weight_games)
        prior = cur["player_id"].map(prior_map).fillna(league_prior).to_numpy()
        baseline = w * courant + (1 - w) * prior
        y = cur["minutes"].to_numpy()
        return rmse(y[mask], baseline[mask]), int(mask.sum())

    candidats = [
        ("mono hl=1.5", 1.5, None, 1.0, 6.0),
        ("mono hl=2 (retenu)", 2.0, None, 1.0, 3.0),
        ("mono hl=3", 3.0, None, 1.0, 6.0),
        ("mono hl=5", 5.0, None, 1.0, 6.0),
        ("mono hl=8", 8.0, None, 1.0, 6.0),
        ("mono hl=10", 10.0, None, 1.0, 6.0),
        ("mono hl=15", 15.0, None, 1.0, 6.0),
        ("mono hl=20", 20.0, None, 1.0, 6.0),
        ("deux paliers 5/10 w=0.6", 5.0, 10.0, 0.6, 6.0),
        ("deux paliers 5/10 w=0.8", 5.0, 10.0, 0.8, 6.0),
        ("deux paliers 5/10 w=0.9", 5.0, 10.0, 0.9, 6.0),
        ("deux paliers 3/10 w=0.7", 3.0, 10.0, 0.7, 6.0),
        ("deux paliers 3/8 w=0.7", 3.0, 8.0, 0.7, 6.0),
    ]

    print(f"{'config':<24}{'RMSE':>10}{'n':>8}")
    for label, hs, hl, ws_, pw in candidats:
        r, n = evaluer(hs, hl, ws_, pw)
        print(f"{label:<24}{r:10.4f}{n:8d}")

    print("\n--- balayage fin (mono-palier) demi-vie x prior_weight_games ---")
    print(f"{'half_life':>10}{'prior_w=1':>12}{'prior_w=3':>12}{'prior_w=6':>12}")
    for hl in (1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 8.0):
        vals = [evaluer(hl, None, 1.0, pw)[0] for pw in (1.0, 3.0, 6.0)]
        print(f"{hl:>10.1f}" + "".join(f"{v:12.4f}" for v in vals))


if __name__ == "__main__":
    main()
