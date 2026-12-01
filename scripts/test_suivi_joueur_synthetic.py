"""Validation du suivi cumulé par joueur et des marqueurs ★ / ✗.

Critère arbitré : `docs/DECISIONS.md`, 2026-10-01, « Critère du marqueur ★, et
marqueur ✗ ». Vérité connue par construction :

1. Joueurs calibrés (dd ~ Bernoulli(p), p variant d'un soir à l'autre) contre
   joueurs biaisés (Bernoulli(p + 0,15)), n = 80 : les premiers ont ★, les
   seconds ✗, en grande majorité.
2. Sur ~2 000 joueurs calibrés, la part de ✗ reste proche de 5 % : c'est le
   taux de faux positifs attendu, pas un bug.
3. n < 25 : aucun marqueur ; `z`, `ecart` et `ic95` égaux à la formule écrite
   à la main sur un petit cas.
4. Joueur absent (pas de box score) : exclu, le pari étant remboursé
   (amendement du 03/10/2026) ; probabilité suivie P(DD | joue).
5. Pas de fuite temporelle (règle 8) : le marqueur de la soirée D n'utilise
   que les soirées strictement antérieures. Falsifier tout à partir de D ne
   change rien.

Aucun accès réseau, aucun accès à la base.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.analysis import calibration as C

ETOILE, CROIX = "★", "✗"


def check(label, cond):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    assert cond, label


def simuler(rng, n_joueurs: int, n_soirs: int, biais: float,
            p_lo: float, p_hi: float, id0: int = 0) -> pd.DataFrame:
    """Une ligne par (joueur, soirée), chaque joueur dans sa propre équipe."""
    debut = pd.Timestamp("2026-05-01")
    rows = []
    for j in range(n_joueurs):
        p = rng.uniform(p_lo, p_hi, n_soirs)
        y = rng.uniform(size=n_soirs) < np.clip(p + biais, 0, 1)
        for k in range(n_soirs):
            rows.append({"slate_date": (debut + pd.Timedelta(days=k)).date(),
                         "player_id": id0 + j, "team_id": id0 + j,
                         "player_name": f"J{id0 + j}",
                         "p_dd": p[k], "dd_reel": bool(y[k])})
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(20261001)
    check("seuils lus dans config (25, 1,96)",
          config.SUIVI_MIN_EVALUATIONS == 25 and config.SUIVI_Z_SEUIL == 1.96)

    print("\n### 1. Calibrés contre biaisés de +15 pt, n = 80")
    cal = simuler(rng, 200, 80, 0.0, 0.05, 0.60, id0=0)
    bia = simuler(rng, 200, 80, 0.15, 0.05, 0.45, id0=10_000)
    s = C.suivi_par_joueur(pd.concat([cal, bia], ignore_index=True))
    s_cal = s[s["player_id"] < 10_000]
    s_bia = s[s["player_id"] >= 10_000]
    part_etoile = float((s_cal["marqueur"] == ETOILE).mean())
    part_croix = float((s_bia["marqueur"] == CROIX).mean())
    print(f"  calibrés : {100*part_etoile:.1f} % ★ | biaisés : {100*part_croix:.1f} % ✗")
    check("tous les joueurs ont n = 80", (s["n"] == 80).all())
    check("grande majorité des calibrés en ★ (> 85 %)", part_etoile > 0.85)
    check("grande majorité des biaisés en ✗ (> 75 %)", part_croix > 0.75)
    check("écart moyen des biaisés proche de +15 pt",
          abs(s_bia["ecart"].mean() - 0.15) < 0.02)
    check("|z| ≥ seuil  ⇔  |écart| ≥ demi-largeur d'IC",
          ((s["z"].abs() >= config.SUIVI_Z_SEUIL)
           == (s["ecart"].abs() >= s["ic95"])).all())

    print("\n### 2. Taux de ✗ sur ~2 000 joueurs calibrés")
    nul = simuler(rng, 2000, 40, 0.0, 0.10, 0.60)
    s2 = C.suivi_par_joueur(nul)
    taux = float((s2["marqueur"] == CROIX).mean())
    print(f"  ✗ par hasard : {100*taux:.2f} % (attendu ≈ 5 %)")
    check("taux de faux positifs proche de 5 % (3-7,5 %)", 0.03 <= taux <= 0.075)

    print("\n### 3. Seuil n ≥ 25, formule à la main")
    p = np.array([0.2, 0.5, 0.8])
    y = np.array([1, 0, 1])
    petit = pd.DataFrame({"slate_date": pd.date_range("2026-05-01", periods=3).date,
                          "player_id": 1, "team_id": 1, "p_dd": p,
                          "dd_reel": y.astype(bool)})
    r = C.suivi_par_joueur(petit).iloc[0]
    v = 0.2 * 0.8 + 0.5 * 0.5 + 0.8 * 0.2           # 0,57
    resid = (1 - 0.2) + (0 - 0.5) + (1 - 0.8)          # 0,5
    print(f"  z = {r['z']:.6f} (main : {resid/np.sqrt(v):.6f})")
    check("z = Σ(y − p) / √Σp(1 − p)", abs(r["z"] - resid / np.sqrt(v)) < 1e-12)
    check("écart = moyenne(y − p)", abs(r["ecart"] - resid / 3) < 1e-12)
    check("IC = 1,96 × √Σp(1 − p) / n", abs(r["ic95"] - 1.96 * np.sqrt(v) / 3) < 1e-12)
    check("n = 3 : aucun marqueur", r["marqueur"] == "")

    # même joueur biaisé à l'extrême : 24 évaluations -> rien, 25 -> ✗
    ext = simuler(rng, 1, 25, 0.0, 0.05, 0.05)
    ext["dd_reel"] = True
    s24 = C.suivi_par_joueur(ext.iloc[:24]).iloc[0]
    s25 = C.suivi_par_joueur(ext).iloc[0]
    check("n = 24, biais énorme : aucun marqueur", s24["marqueur"] == "")
    check("n = 25, biais énorme : ✗", s25["marqueur"] == CROIX)

    print("\n### 4. Absents exclus, probabilité P(DD | joue) (amendement du 03/10)")
    d0 = pd.Timestamp("2026-05-01").date()
    abs_df = pd.DataFrame([
        # a joué, liste récente : P(DD | joue) lue dans p_dd_joue
        {"slate_date": d0, "player_id": 1, "team_id": 1, "p_dd": 0.30,
         "p_joue": 0.5, "p_dd_joue": 0.45, "dd_reel": True},
        # absent (pas de box score) : pari remboursé -> exclu
        {"slate_date": d0, "player_id": 2, "team_id": 1, "p_dd": 0.10,
         "p_joue": 0.5, "p_dd_joue": 0.20, "dd_reel": None},
        # a joué, liste antérieure à la colonne : p_dd / p_joue
        {"slate_date": d0, "player_id": 3, "team_id": 2, "p_dd": 0.20,
         "p_joue": 0.5, "p_dd_joue": None, "dd_reel": False},
    ])
    s4 = C.suivi_par_joueur(abs_df).set_index("player_id")
    check("absent exclu du suivi", 2 not in s4.index)
    check("P(DD | joue) lue dans p_dd_joue",
          abs(s4.loc[1, "ecart"] - (1 - 0.45)) < 1e-12)
    check("liste antérieure : P(DD | joue) = p_dd / p_joue",
          abs(s4.loc[3, "ecart"] - (0 - 0.40)) < 1e-12)

    print("\n### 5. Fuite temporelle : falsifier le futur à partir de D")
    hist = simuler(rng, 30, 60, 0.0, 0.05, 0.60, id0=50_000)
    hist.loc[hist["player_id"] % 3 == 0, "dd_reel"] = True   # quelques ✗ réels
    D = pd.Timestamp("2026-06-01").date()
    ref = C.suivi_par_joueur(hist, avant=D)
    faux = hist.copy()
    futur = faux["slate_date"] >= D
    faux.loc[futur, "dd_reel"] = ~faux.loc[futur, "dd_reel"].astype(bool)
    faux.loc[futur, "p_dd"] = 0.999
    nouveaux = faux[futur].copy()
    nouveaux["player_id"] += 1_000                            # joueurs du futur
    faux = pd.concat([faux, nouveaux], ignore_index=True)
    test = C.suivi_par_joueur(faux, avant=D)
    check("le passé ne bouge pas d'un chiffre",
          ref.reset_index(drop=True).equals(test.reset_index(drop=True)))
    check("la soirée D elle-même est exclue (strictement antérieur)",
          (ref["n"] == (hist.loc[hist["slate_date"] < D]
                        .groupby("player_id").size().loc[ref["player_id"]].values)).all())
    check("le test a bien des marqueurs à protéger",
          (ref["marqueur"] == CROIX).any() and (ref["marqueur"] == ETOILE).any())

    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
