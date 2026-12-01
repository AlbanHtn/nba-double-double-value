"""Le module `possessions` mérite-t-il davantage que sa forme mince actuelle ?

Trois mesures qui, ensemble, ont dicté de le garder minimal. Ce script existe
pour que la décision reste vérifiable et se révise si les chiffres changent.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.possessions import pace as P


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main() -> None:
    con = db.connect(read_only=True)
    tg = con.execute("SELECT * FROM team_game WHERE season_type = 'RS'").df()
    pg = con.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    con.close()
    if tg.empty:
        raise SystemExit("team_game vide — lancer scripts/run_ingest.py d'abord.")

    gp = P.game_pace(tg)
    L = ["=" * 74, "MODULE POSSESSIONS — ce que le pace pèse réellement",
         "=" * 74, "",
         f"{len(tg)} lignes équipe-match, {tg.game_id.nunique()} matchs", ""]

    # --- 1. Dispersion du pace ---------------------------------------------
    L.append("--- 1. Distribution du pace par match ---")
    for s, g in gp.groupby("season"):
        L.append(f"  {s} : moyenne {g['pace'].mean():6.2f}  écart-type "
                 f"{g['pace'].std():5.2f}  [{g['pace'].min():.1f} ; "
                 f"{g['pace'].max():.1f}]")

    # --- 2. Part de variance des possessions joueur ------------------------
    d = pg[pg["minutes"] > 0].merge(gp[["game_id", "pace"]], on="game_id")
    cv_m = d["minutes"].std() / d["minutes"].mean()
    cv_p = d["pace"].std() / d["pace"].mean()
    part = 100.0 * cv_p ** 2 / (cv_p ** 2 + cv_m ** 2)
    L += ["", "--- 2. Qui fait varier les possessions d'un joueur ? ---",
          f"  coefficient de variation des minutes : {cv_m:.4f}",
          f"  coefficient de variation du pace     : {cv_p:.4f}",
          f"  -> part de variance imputable au pace : {part:.2f} %"]

    # --- 3. Prévisibilité du pace ------------------------------------------
    wf = P.walk_forward_pace(tg, config.MINUTES_TEST_SEASON)
    L += ["", f"--- 3. Prévisibilité du pace ({config.MINUTES_TEST_SEASON}, "
          f"n={len(wf)}) ---",
          f"  K de shrinkage estimé sur les saisons antérieures : "
          f"{wf['shrink_k'].iloc[0]:.1f} matchs",
          f"  écart-type du pace à prédire : {wf['pace'].std():.2f}",
          f"  moyenne de ligue seule  : RMSE {rmse(wf['pace'], wf['pace_ligue']):.3f}",
          f"  rating d'équipe seul    : RMSE {rmse(wf['pace'], wf['team_rating']):.3f}",
          f"  multiplicatif éq × adv  : RMSE {rmse(wf['pace'], wf['pace_prevu']):.3f}"]
    gain = 100.0 * (rmse(wf["pace"], wf["pace_ligue"])
                    - rmse(wf["pace"], wf["pace_prevu"])) / rmse(wf["pace"], wf["pace_ligue"])
    L.append(f"  -> gain du modèle complet sur la moyenne de ligue : {gain:.1f} %")

    # --- 4. Taux par possession vs per-36 ----------------------------------
    d2 = pg[pg["minutes"] >= 5].merge(gp[["game_id", "pace"]], on="game_id")
    d2["poss_j"] = d2["pace"] * d2["minutes"] / 48.0
    d2 = d2.sort_values("game_date")
    d2["rang"] = d2.groupby(["player_id", "season"]).cumcount()
    d2["n_tot"] = d2.groupby(["player_id", "season"])["minutes"].transform("size")
    d2 = d2[d2["n_tot"] >= 40]
    d2["moitie"] = d2["rang"] >= d2["n_tot"] / 2

    a = d2[~d2["moitie"]].groupby(["player_id", "season"]).agg(
        min_a=("minutes", "sum"), poss_a=("poss_j", "sum"),
        **{f"{c}_a": (c, "sum") for c in config.CATEGORIES})
    j = d2[d2["moitie"]].merge(a, on=["player_id", "season"])

    L += ["", "--- 4. Taux par possession vs per-36 ---",
          "  (taux estimé sur la 1re moitié de saison, compteurs prédits sur "
          "la 2e)",
          f"  {len(j)} lignes, {j['player_id'].nunique()} joueurs", "",
          f"  {'cat':>5}{'per-36':>10}{'par poss.':>12}{'gain':>9}"]
    for c in config.CATEGORIES:
        p36 = 36.0 * j[f"{c}_a"] / j["min_a"].clip(lower=1) * j["minutes"] / 36.0
        p100 = 100.0 * j[f"{c}_a"] / j["poss_a"].clip(lower=1) * j["poss_j"] / 100.0
        r36, r100 = rmse(j[c], p36), rmse(j[c], p100)
        L.append(f"  {c:>5}{r36:10.4f}{r100:12.4f}{100*(r36-r100)/r36:8.2f}%")

    L += ["",
          "  Conclusion : la quantité par possession est la bonne quantité",
          "  théorique et elle est gratuite, mais elle ne change pas le",
          "  résultat. Le module reste mince — pas de machinerie",
          "  distributionnelle propre, la distribution des possessions se",
          "  déduit de celle des minutes par un facteur d'échelle.", ""]

    rapport = "\n".join(L)
    print(rapport)
    out = config.REPORTS_DIR / "possessions_report.txt"
    out.write_text(rapport, encoding="utf-8")
    print(f"(rapport écrit dans {out})")


if __name__ == "__main__":
    main()
