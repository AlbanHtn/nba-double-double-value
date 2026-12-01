"""Le potentiel à minutes hautes se prédit-il depuis les matchs à minutes basses ?

    DDVALUE_LEAGUE=nba python scripts/run_reperage_eval.py

Mesure derrière la colonne « P(DD) à 30 min » de l'onglet « À suivre »
(DECISIONS 2026-10-17). Joueur-saisons de saison régulière avec >= 10 matchs à
8-22 min ET >= 5 matchs à >= REPERAGE_MINUTES_HAUTES. Chaque match « haut » est
prédit, à ses minutes réalisées, depuis les seuls matchs « bas » de la même
saison. Biais prédit − observé, IC 95 % par bootstrap de grappes joueur-saison.
Méthodes : `reference.p_dd_taux` (production), la même avec surdispersion
binomiale négative (moments), le logit `reference._logit_dd`.
Sortie : `reports/<ligue>/reperage_eval_report.txt`. Lecture personnelle.
"""

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.analysis import reference as RF

BAS = (8.0, 22.0)
MIN_BAS, MIN_HAUT = 10, 5


def p_dd_nb(taux, disp, m):
    q = []
    for t, k in zip(taux, disp):
        mu = t * m
        if k <= 0 or mu <= 0:
            q.append(stats.poisson.sf(config.DD_THRESHOLD - 1, mu))
        else:
            n = 1 / k
            q.append(stats.nbinom.sf(config.DD_THRESHOLD - 1, n, n / (n + mu)))
    q = np.array(q)
    return 1 - np.prod(1 - q) - sum(q[i] * np.prod(np.delete(1 - q, i)) for i in range(len(q)))


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    con = duckdb.connect(str(config.REFERENCE_DB_PATH), read_only=True)
    d = RF.drapeaux_dd(con.execute(
        "SELECT season, game_id, player_id, minutes, pts, reb, ast, stl, blk "
        "FROM player_game WHERE season_type = 'RS'").df())
    con.close()
    lignes = []
    for (s, pid), g in d.groupby(["season", "player_id"]):
        bas = g[g["minutes"].between(*BAS)]
        haut = g[g["minutes"] >= config.REPERAGE_MINUTES_HAUTES]
        if len(bas) < MIN_BAS or len(haut) < MIN_HAUT:
            continue
        taux = bas[RF.CATS_OFF].sum().to_numpy(float) / bas["minutes"].sum()
        mu = np.outer(bas["minutes"].to_numpy(float), taux)
        x = bas[RF.CATS_OFF].to_numpy(float)
        den = (mu ** 2).sum(axis=0)
        disp = np.where(den > 0, np.maximum((((x - mu) ** 2) - mu).sum(axis=0) / np.where(den > 0, den, 1), 0), 0)
        xm, y = bas["minutes"].to_numpy(float), bas["dd_off"].to_numpy(float)
        for m, obs in zip(haut["minutes"], haut["dd_off"]):
            lg = RF._logit_dd(xm, y, np.ones(len(xm)), m)
            lignes.append({"grappe": f"{s}-{pid}", "obs": obs, "taux": RF.p_dd_taux(taux, m),
                           "nb": p_dd_nb(taux, disp, m), "logit": np.nan if lg is None else lg})
    r = pd.DataFrame(lignes)
    rng = np.random.default_rng(0)

    def biais(col, masque=None):
        rr = r if masque is None else r[masque]
        a = rr.groupby("grappe").agg(o=("obs", "sum"), p=(col, "sum"), n=("obs", "size"))
        e = (a["p"].sum() - a["o"].sum()) / a["n"].sum()
        bs = []
        for _ in range(1000):
            b = a.iloc[rng.integers(0, len(a), len(a))]
            bs.append((b["p"].sum() - b["o"].sum()) / b["n"].sum())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return f"prédit {rr[col].mean():.3f}, observé {rr['obs'].mean():.3f}, biais {100 * e:+.1f} pt [{100 * lo:+.1f} ; {100 * hi:+.1f}]"

    L = [f"POTENTIEL À MINUTES HAUTES — {config.LEAGUE}, saisons régulières {d['season'].min()} à {d['season'].max()}",
         f"{r['grappe'].nunique()} joueur-saisons (>= {MIN_BAS} matchs à {BAS[0]:g}-{BAS[1]:g} min et >= {MIN_HAUT} "
         f"à >= {config.REPERAGE_MINUTES_HAUTES:g} min), {len(r)} matchs hauts prédits depuis les matchs bas.", "",
         f"taux (production, p_dd_taux) : {biais('taux')}",
         f"taux + surdispersion NB      : {biais('nb')}"]
    ok = r["logit"].notna()
    L.append(f"logit (calculable sur {ok.mean():.0%} des matchs) : {biais('logit', ok)}")
    r["q"] = pd.qcut(r["taux"], 5, duplicates="drop")
    L += ["", "Par quintile de prédiction (taux) :",
          r.groupby("q", observed=True).agg(n=("obs", "size"), predit=("taux", "mean"),
                                            observe=("obs", "mean")).round(3).to_string()]
    txt = "\n".join(L)
    print(txt)
    out = config.REPORTS_DIR / "reperage_eval_report.txt"
    out.write_text(txt + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
