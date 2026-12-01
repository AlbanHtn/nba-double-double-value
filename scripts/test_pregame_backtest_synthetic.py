"""Backtest du chemin pré-match (`run_pregame_backtest.py`, audit M1), vérité connue.

Quatre questions :
1. `biais_grappe` retrouve-t-il un biais planté, et son IC par grappe
   joueur couvre-t-il la vérité quand chaque joueur a son propre biais
   (corrélation intra-grappe, que l'IC ligne à ligne sous-estime) ?
2. `decision` rejette-t-il le bras (a) quand il surestime de 6 pt en début de
   saison (D1), et pas quand les deux bras sont calibrés ?
3. D2 détecte-t-il un « signal de forme » qui n'est que du bruit (P_a gonflé
   de 5 pt au-dessus de P_b, issue tirée selon P_b) ?
4. De bout en bout sur un monde synthétique : les deux bras produisent des
   lignes, diffèrent, et falsifier le futur ne change aucune prédiction passée
   (règle 8).

Aucun accès réseau ni base.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ddvalue import config
import run_pregame_backtest as BT
from test_pipeline_synthetic import simuler


def check(label, cond):
    status = "OK" if cond else "FAIL"
    print(f"  [{status}] {label}")
    assert cond, label


def lignes(rng, n_joueurs, n_par_joueur, biais, bras, seg=True, idx_max=15):
    """Tableau long synthétique, au format de `backtest`."""
    rows = []
    for j in range(n_joueurs):
        p = rng.uniform(0.2, 0.5, n_par_joueur)
        y = (rng.uniform(size=n_par_joueur) < np.clip(p - biais, 0, 1)).astype(float)
        for k in range(n_par_joueur):
            rows.append({"date": pd.Timestamp("2025-10-21") + pd.Timedelta(days=k),
                         "player_id": j, "bras": bras, "p": p[k], "y": y[k],
                         "archetype": config.SEGMENT_ARCHETYPE if seg else "wing",
                         "minutes_prevues": 28.0, "game_idx": k % idx_max})
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(2026)

    print("\n### 1. Biais par grappe")
    d = lignes(rng, 60, 40, 0.05, "a")
    m, lo, hi = BT.biais_grappe(d["p"], d["y"], d["player_id"])
    print(f"  biais planté +5 pt : estimé {100*m:+.2f} pt [{100*lo:+.2f} ; {100*hi:+.2f}]")
    check("biais retrouvé à ±1,5 pt", abs(m - 0.05) < 0.015)
    check("l'IC exclut 0 et couvre +5 pt", lo > 0 and lo <= 0.05 <= hi)
    # Biais propre à chaque joueur (écart-type 12 pt, moyenne 0), 60 lignes par
    # joueur : corrélation intra-grappe forte. Calibré le 03/10/2026 sur 300
    # répétitions : IC par grappe 91,7 %, IC ligne à ligne 64 % — le test
    # sépare les deux, ce que le monde à 8 pt / 30 lignes ne faisait pas (87 %).
    couvert = couvert_ligne = 0
    for r in range(300):
        g = np.random.default_rng(100 + r)
        b_j = g.normal(0, 0.12, 40)
        p = g.uniform(0.2, 0.5, (40, 60))
        y = (g.uniform(size=(40, 60)) < np.clip(p - b_j[:, None], 0, 1)).astype(float)
        gr = np.repeat(np.arange(40), 60)
        _, lo_r, hi_r = BT.biais_grappe(p.ravel(), y.ravel(), gr, n_boot=500, seed=r)
        couvert += lo_r <= 0 <= hi_r
        e = (p - y).ravel()
        se = e.std(ddof=1) / np.sqrt(len(e))
        couvert_ligne += e.mean() - 1.96 * se <= 0 <= e.mean() + 1.96 * se
    print(f"  couverture de 0, biais par joueur : grappe {couvert}/300, "
          f"ligne à ligne {couvert_ligne}/300")
    check("IC par grappe : couverture >= 85 %", couvert >= 255)
    check("contrôle : l'IC ligne à ligne sous-couvre (< 80 %), le test discrimine",
          couvert_ligne < 240)

    print("\n### 2. D1")
    res_biais = pd.concat([lignes(rng, 50, 30, 0.06, "a"), lignes(rng, 50, 30, 0.0, "b")])
    dec = BT.decision(res_biais)
    print(f"  (a) +6 pt : biais {100*dec['D1_a']['biais']:+.2f}, rejet {dec['D1_a']['rejet']}")
    check("bras (a) surestimant de 6 pt : rejeté", dec["D1_a"]["rejet"])
    check("-> bras (b) en production", dec["bras_b_en_production"])
    res_ok = pd.concat([lignes(rng, 50, 30, 0.0, "a"), lignes(rng, 50, 30, 0.0, "b")])
    dec_ok = BT.decision(res_ok)
    print(f"  calibrés : biais (a) {100*dec_ok['D1_a']['biais']:+.2f}, rejet "
          f"{dec_ok['D1_a']['rejet']} ; D2 n = {dec_ok['D2']['n']}")
    check("deux bras calibrés : pas de rejet, FORM_* validés",
          not dec_ok["D1_a"]["rejet"] and not dec_ok["bras_b_en_production"])
    hors = BT.decision(pd.concat([lignes(rng, 30, 30, 0.10, "a", seg=False),
                                  lignes(rng, 30, 30, 0.0, "b", seg=False)]))
    check("hors segment : rien n'est évalué", hors["D1_a"] is None)

    print("\n### 3. D2 : forme qui gonfle P sans prédire y")
    b = lignes(rng, 60, 30, 0.0, "b")
    a = b.copy()
    a["bras"] = "a"
    a["p"] = b["p"] + 0.05                    # forme : +5 pt, l'issue suit P_b
    dec2 = BT.decision(pd.concat([a, b]))
    print(f"  D2 : n = {dec2['D2']['n']}, P_a − y {100*dec2['D2']['biais']:+.2f} pt, "
          f"rejet {dec2['D2']['rejet']}")
    check("D2 voit le bruit de forme", dec2["D2"]["rejet"])

    print("\n### 4. Bout en bout, monde synthétique, fuite temporelle")
    pg, tg = simuler()
    saison = "S2"
    # Bras (a) fixé ici en mémoire courte (valeurs WNBA), indépendamment du
    # profil : depuis M1 (04/10/2026), le profil NBA EST le bras (b).
    BT.BRAS = {"a": {"FORM_HALF_LIFE_SHORT": 2.0, "FORM_SHORT_WEIGHT": 1.0,
                     "FORM_PRIOR_WEIGHT_GAMES": 3.0, "FORM_HALF_LIFE_RATES": 3.5,
                     "FORM_PRESENCE_SIGMA_BOOST": 0.6},
               "b": BT.BRAS["b"]}
    dates = sorted(pg.loc[pg["season"] == saison, "game_date"].unique())[20:23]
    res = BT.backtest(pg, tg, saison, n_sims=2000, dates=dates, journal=lambda *_: None)
    check("deux bras, des lignes pour chaque", set(res["bras"]) == {"a", "b"}
          and (res.groupby("bras").size() > 0).all())
    check("colonnes attendues, P dans [0, 1]",
          {"p", "y", "game_idx", "archetype", "minutes_prevues"} <= set(res.columns)
          and res["p"].between(0, 1).all())
    pa = res[res["bras"] == "a"].set_index(["date", "player_id"])["p"]
    pb = res[res["bras"] == "b"].set_index(["date", "player_id"])["p"]
    check("les deux bras diffèrent", float((pa - pb.reindex(pa.index)).abs().max()) > 1e-6)

    dernier = pd.Timestamp(dates[-1])
    faux = pg.copy()
    futur = faux["game_date"] > dernier
    for c in config.CATEGORIES:
        faux.loc[futur, c] = faux.loc[futur, c] * 4 + 15
    faux.loc[futur, "minutes"] = faux.loc[futur, "minutes"] * 0.3
    tg_faux = tg.copy()
    tg_faux.loc[tg_faux["game_date"] > dernier, "fga"] *= 1.8
    res_f = BT.backtest(faux, tg_faux, saison, n_sims=2000, dates=dates,
                        journal=lambda *_: None)
    ecart = float((res.set_index(["bras", "date", "player_id"])["p"]
                   - res_f.set_index(["bras", "date", "player_id"])["p"]).abs().max())
    print(f"  écart max après falsification du futur : {ecart:.2e}")
    check("aucune fuite temporelle", ecart < 1e-12)

    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
