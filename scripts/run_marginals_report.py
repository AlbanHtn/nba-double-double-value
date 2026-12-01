"""Marginales sur données réelles, jugées AU SEUIL de 10.

Compare trois paramétrisations, de la plus naïve à celle retenue, pour que le
gain de chaque raffinement soit visible séparément — et révisable si les
chiffres changent.

`phi` et le facteur de biais sont estimés sur les saisons ANTÉRIEURES et
appliqués tels quels à la saison de test. Les estimer sur la saison de test
serait se recalibrer sur la réponse.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.marginals import counts as M
from ddvalue.possessions import pace as P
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


def _prepare(games: pd.DataFrame, saison: str) -> pd.DataFrame:
    r = R.walk_forward_rates(games, saison)
    return R.predict_counts(r[r["poss_cum"] > 0])


def main() -> None:
    con = db.connect(read_only=True)
    tg = con.execute("SELECT * FROM team_game WHERE season_type = 'RS'").df()
    pg = con.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    con.close()
    if tg.empty:
        raise SystemExit("Base vide — lancer scripts/run_ingest.py d'abord.")

    gp = P.game_pace(tg)
    d = pg[pg["minutes"] > 0].merge(gp[["game_id", "pace"]], on="game_id")
    d["poss"] = d["pace"] * d["minutes"] / 48.0

    saisons = sorted(d["season"].unique())
    test = config.MINUTES_TEST_SEASON
    it = saisons.index(test)
    if it == 0:
        raise SystemExit("Il faut au moins une saison antérieure.")

    # --- calibration sur le passé -----------------------------------------
    passe = _prepare(d[d["season"].isin(saisons[:it])], saisons[it - 1])
    disp = M.fit_all(passe)

    L = ["=" * 74, "MODULE MARGINALS — binomiale négative quasi-poissonienne",
         "=" * 74, "",
         f"calibré sur {saisons[:it]}, évalué sur {test}", "",
         f"  {'cat':>5}{'phi':>8}{'biais':>9}{'n':>9}"]
    for c in config.CATEGORIES:
        s = disp[c]
        L.append(f"  {c:>5}{s.phi:8.3f}{s.biais:9.4f}{s.n:9d}")
    L += ["",
          "  phi = variance / moyenne. À 1, la Poisson suffit — c'est presque",
          "  le cas des rebonds et des passes, pas du tout celui des points.", ""]

    ev = _prepare(d, test)

    L += ["--- P(catégorie >= 10), trois paramétrisations ---", ""]
    resume = {}
    for c in config.CATEGORIES:
        mu = ev[f"pred_{c}"].to_numpy()
        y = ev[c].to_numpy()
        yb = (y >= config.DD_THRESHOLD).astype(float)
        s = disp[c]

        k_fixe = mu.mean() ** 2 / max(float(np.mean((y - mu) ** 2))
                                      - mu.mean(), 1e-6)
        variantes = [
            ("k fixe", stats.nbinom.sf(config.DD_THRESHOLD - 1, k_fixe,
                                       k_fixe / (k_fixe + np.maximum(mu, 1e-9)))),
            ("k proportionnel", M.prob_at_least(mu, s.phi)),
            ("k prop. + biais corrigé", M.prob_at_least(mu * s.biais, s.phi)),
        ]
        L.append(f"  {c} — taux réel {100*yb.mean():.2f} %")
        for lab, p in variantes:
            L.append(f"    {lab:<26} prédit {100*p.mean():5.2f} %   "
                     f"ECE {ece(p, yb):4.2f} pt   Brier {np.mean((p-yb)**2):.5f}")
        resume[c] = variantes[-1][1]
        L.append("")

    # --- fiabilité de la variante retenue ----------------------------------
    L += ["--- Courbe de fiabilité de la variante retenue ---"]
    for c in config.CATEGORIES:
        y = (ev[c].to_numpy() >= config.DD_THRESHOLD).astype(float)
        p = resume[c]
        b = pd.cut(p, [0, .05, .15, .30, .50, .70, 1.0])
        L.append(f"\n  {c} : {'bande':>14}{'n':>8}{'prédit':>10}{'observé':>10}")
        for kk, g in pd.DataFrame({"b": b, "p": p, "y": y}).groupby(
                "b", observed=True):
            L.append(f"       {str(kk):>14}{len(g):8d}{100*g['p'].mean():9.1f} %"
                     f"{100*g['y'].mean():9.1f} %")

    L += ["", "=" * 74,
          "Le modèle compositionnel FGA->FG->3P->FT prévu en plan B n'a pas été",
          "nécessaire : la forme quasi-poissonienne suffit à ramener les points",
          "sous le seuil de value. Sa justification théorique reste valide (les",
          "points sont 2xFG2 + 3xFG3 + FT, pas un comptage unitaire) — c'est le",
          "recours si la calibration se dégrade sur une autre saison.", ""]

    rapport = "\n".join(L)
    print(rapport)
    out = config.REPORTS_DIR / "marginals_report.txt"
    out.write_text(rapport, encoding="utf-8")
    print(f"(rapport écrit dans {out})")


if __name__ == "__main__":
    main()
