"""Balayage RMSE/ECE : le calendrier d'équipe aide-t-il les TAUX pts/reb/ast ?

Contrepartie de `sweep_form_halflife.py` pour les taux — cf.
`docs/JOURNAL.md`, 2026-08-06. Réponse mesurée : NON, contrairement aux minutes.
L'ancien mécanisme (`walk_forward_rates`, matchs joués, demi-vie 15) reste
au moins aussi bon que le calendrier d'équipe à n'importe quelle demi-vie
testée. `predict_pregame_rates` a donc été laissé sur l'ancien mécanisme.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db, recency as RC
from ddvalue.possessions import pace as PACE
from ddvalue.rates import player_rates as R


def ece(p, y, nb: int = 10) -> float:
    p, y = np.asarray(p), np.asarray(y)
    b = np.clip((p * nb).astype(int), 0, nb - 1)
    t = 0.0
    for i in range(nb):
        s = b == i
        if s.sum():
            t += s.mean() * abs(p[s].mean() - y[s].mean())
    return 100.0 * t


def p_seuil(mu, k, seuil: int = config.DD_THRESHOLD):
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-6)
    return stats.nbinom.sf(seuil - 1, k, k / (k + mu))


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main() -> None:
    con = db.connect(read_only=True)
    tg = con.execute("SELECT * FROM team_game WHERE season_type = 'RS'").df()
    pg = con.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    con.close()
    pg["game_date"] = pd.to_datetime(pg["game_date"])
    tg["game_date"] = pd.to_datetime(tg["game_date"])

    test = config.MINUTES_TEST_SEASON
    gp = PACE.game_pace(tg)
    d = pg[pg["minutes"] > 0].merge(gp[["game_id", "pace"]], on="game_id")
    d["poss"] = d["pace"] * d["minutes"] / 48.0

    seasons = sorted(d["season"].unique())
    idx = seasons.index(test)
    passe = d[d["season"].isin(seasons[:idx])]
    ks = {c: R._k_par_categorie(passe, c) for c in config.CATEGORIES}
    prec = d[d["season"] == seasons[idx - 1]]
    g = prec.groupby("player_id").agg(
        p=("poss", "sum"), **{c: (c, "sum") for c in config.CATEGORIES})
    prior = {c: (g[c] / g["p"].clip(lower=1.0)).to_dict() for c in config.CATEGORIES}
    moy_ligue = {c: float(passe[c].sum() / max(passe["poss"].sum(), 1.0))
                for c in config.CATEGORIES}

    tgi = PACE.team_game_index(tg)
    cur = d[d["season"] == test].merge(
        tgi[["team_id", "season", "game_id", "team_game_idx"]],
        on=["team_id", "season", "game_id"], how="inner")
    cur["_grp"] = cur["player_id"].astype(str) + "_" + cur["team_id"].astype(str)
    value_cols = ["poss", *config.CATEGORIES]

    def evaluer(half_life_short, half_life_long, w_short):
        ws = RC.weighted_sums(cur, value_cols, "team_game_idx", "_grp",
                              half_life_short, half_life_long, w_short)
        mask = ws["_n"] > 0
        out_rmse, out_ece = {}, {}
        for c in config.CATEGORIES:
            p_prior = cur["player_id"].map(prior[c]).fillna(moy_ligue[c]).to_numpy()
            k = ks[c]
            taux = (ws[c] + p_prior * k) / (ws["poss"] + k)
            mu = taux * cur["poss"].to_numpy()
            y = cur[c].to_numpy()
            out_rmse[c] = rmse(y[mask], mu[mask])
            p0 = p_seuil(mu, k)
            yflag = (y >= config.DD_THRESHOLD).astype(float)
            out_ece[c] = ece(p0[mask], yflag[mask])
        return out_rmse, out_ece, int(mask.sum())

    old_rates = R.walk_forward_rates(d, test)
    old_rates = old_rates[old_rates["poss_cum"] > 0]
    print(f"ANCIEN (matchs joués, ewm halflife={config.RATES_HALF_LIFE_GAMES}) :")
    for c in config.CATEGORIES:
        mu = old_rates[f"taux_{c}"].to_numpy() * old_rates["poss"].to_numpy()
        y = old_rates[c].to_numpy()
        k = ks[c]
        p0 = p_seuil(mu, k)
        yflag = (y >= config.DD_THRESHOLD).astype(float)
        print(f"  {c}: RMSE={rmse(y, mu):.4f}  ECE={ece(p0, yflag):.3f}pt")
    print()

    candidats = [2.0, 4.0, 6.0, 8.0, 12.0, 15.0, 20.0, 30.0]
    for hs in candidats:
        r, e, n = evaluer(hs, None, 1.0)
        print(f"mono hl={hs:<6.0f} n={n}  " +
              "  ".join(f"{c}: RMSE={r[c]:.4f} ECE={e[c]:.3f}pt" for c in config.CATEGORIES))


if __name__ == "__main__":
    main()
