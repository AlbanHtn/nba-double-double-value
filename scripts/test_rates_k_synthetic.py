"""Poids du prior des taux (audit Avdija, DECISIONS 2026-10-23), vérité connue.

Des joueurs aux taux très différents entre eux (pivots contre meneurs) mais
stables d'une saison à l'autre (dérive de 10 % en log). Le prior d'un joueur
est son taux OBSERVÉ la saison précédente. Questions :
1. `_k_saison_a_saison` retrouve le K théorique (erreur du prior / taux) ;
2. `_k_par_categorie` (dispersion entre joueurs) est bien plus faible ;
3. après 1, 3 et 5 matchs de la nouvelle saison, le taux régularisé avec le
   K candidat est plus proche du vrai taux qu'avec le K actuel ;
4. `config.RATES_K_METHODE` aiguille bien entre les deux.
Aucun accès réseau ni base.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.rates import player_rates as R


def check(label, cond):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    assert cond, label


def main() -> None:
    rng = np.random.default_rng(23)
    n_j, n_s, n_m, poss = 400, 4, 60, 45.0
    theta = np.exp(rng.normal(np.log(0.09), 0.6, n_j))         # 0,03 à 0,3 par possession
    vrais = [theta]
    for _ in range(n_s - 1):
        vrais.append(vrais[-1] * np.exp(rng.normal(0, 0.10, n_j)))
    lignes = []
    for s in range(n_s):
        cnt = rng.poisson(vrais[s][:, None] * poss, (n_j, n_m))
        for j in range(n_j):
            for m in range(n_m):
                lignes.append((j, f"S{s}", poss, cnt[j, m], m))
    d = pd.DataFrame(lignes, columns=["player_id", "season", "poss", "reb", "match"])
    passe = d[d["season"] != f"S{n_s - 1}"]

    print("\n### 1-2. K estimés")
    k_cand = R._k_saison_a_saison(passe, "reb")
    k_inter = R._k_par_categorie(passe, "reb")
    obs = passe.groupby(["player_id", "season"])["reb"].sum().unstack() / (n_m * poss)
    c_vrai = np.mean([((vrais[s + 1] - obs[f"S{s}"].to_numpy()) ** 2 / obs[f"S{s}"].to_numpy())
                      for s in range(n_s - 2)])
    k_vrai = 1 / c_vrai
    print(f"  K théorique {k_vrai:.0f}, candidat {k_cand:.0f}, actuel (entre joueurs) {k_inter:.0f}")
    check("K candidat = K théorique à 15 % près", abs(k_cand / k_vrai - 1) < 0.15)
    check("K actuel au moins 5 fois plus faible", k_inter * 5 < k_cand)

    print("\n### 3. Taux régularisé après 1, 3, 5 matchs")
    prior = obs[f"S{n_s - 2}"].to_numpy()
    vrai = vrais[n_s - 1]
    nouv = d[d["season"] == f"S{n_s - 1}"]
    for n in (1, 3, 5):
        c = nouv[nouv["match"] < n].groupby("player_id")["reb"].sum().to_numpy()
        p = n * poss
        err = {nom: float(np.mean(((c + prior * k) / (p + k) - vrai) ** 2))
               for nom, k in (("candidat", k_cand), ("actuel", k_inter))}
        print(f"  {n} match(s) : MSE candidat {err['candidat']:.2e}, actuel {err['actuel']:.2e}")
        check(f"{n} match(s) : le K candidat prédit mieux le vrai taux", err["candidat"] < err["actuel"])

    print("\n### 4. Aiguillage")
    ancien = config.RATES_K_METHODE
    try:
        config.RATES_K_METHODE = "saison"
        check("'saison' -> K candidat", R._k(passe, "reb") == k_cand)
        config.RATES_K_METHODE = "inter"
        check("'inter' -> K actuel", R._k(passe, "reb") == k_inter)
    finally:
        config.RATES_K_METHODE = ancien
    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
