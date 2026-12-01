"""Validation de la chaîne complète assemblée, sur données synthétiques.

Le test central est celui de la fuite : une liste du soir qui bougerait quand
on falsifie l'avenir serait invalide en production, quelle que soit la qualité
des modules pris isolément. Les fonctions glissantes ont déjà été testées une à
une ; ce qu'on vérifie ici, c'est que leur ASSEMBLAGE ne réintroduit rien.

Quatre questions :
1. La liste du soir est-elle produite, et les probabilités sont-elles licites ?
2. Falsifier tout ce qui suit la date change-t-il la liste ? (il ne doit pas)
3. Ajouter des saisons FUTURES change-t-il la liste ? (il ne doit pas)
4. La copule donne-t-elle bien un P(DD) supérieur à l'indépendance ?

Aucun accès réseau, aucun accès à la base.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, pipeline

N_EQUIPES = 8
N_JOUEURS = 10
N_MATCHS = 60
DEBUT = pd.Timestamp("2024-10-15")


def check(label, cond):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    assert cond, label


def simuler(seed: int = 606) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base_min = {(t, p): float(rng.uniform(12, 34))
                for t in range(N_EQUIPES) for p in range(N_JOUEURS)}
    taux = {(t, p): {"pts": rng.uniform(.10, .32), "reb": rng.uniform(.04, .16),
                     "ast": rng.uniform(.02, .11)}
            for t in range(N_EQUIPES) for p in range(N_JOUEURS)}

    pl, te = [], []
    for si, saison in enumerate(("S1", "S2")):
        jour = DEBUT + pd.Timedelta(days=400 * si)
        for g in range(N_MATCHS):
            jour += pd.Timedelta(days=2)
            for m in range(N_EQUIPES // 2):
                a, b = 2 * m, 2 * m + 1
                gid = f"{saison}-{g}-{m}"
                for t in (a, b):
                    te.append({"season": saison, "season_type": "RS",
                               "game_id": gid, "game_date": jour, "team_id": t,
                               "minutes": 240.0, "fga": float(rng.integers(80, 95)),
                               "fta": float(rng.integers(15, 30)),
                               "tov": float(rng.integers(8, 20)),
                               "oreb": float(rng.integers(6, 15)),
                               "reb": float(rng.integers(38, 52))})
                    for p in range(N_JOUEURS):
                        if rng.uniform() < 0.12:
                            continue
                        mn = float(np.clip(rng.normal(base_min[(t, p)], 6), 0, 44))
                        poss = 100.0 * mn / 48.0
                        pl.append({
                            "season": saison, "season_type": "RS",
                            "game_id": gid, "game_date": jour,
                            "player_id": t * 100 + p,
                            "player_name": f"J{t}_{p}", "team_id": t,
                            "minutes": mn,
                            **{c: float(rng.poisson(taux[(t, p)][c] * poss))
                               for c in config.CATEGORIES},
                        })
    return pd.DataFrame(pl), pd.DataFrame(te)


def main() -> None:
    pl, te = simuler()
    dates = sorted(pl.loc[pl["season"] == "S2", "game_date"].unique())
    date = pd.Timestamp(dates[len(dates) // 2])
    print(f"{len(pl)} lignes joueur-match, soirée du {date.date()}")

    print("\n### 1. La liste du soir est produite et licite")
    slate = pipeline.predict_slate(pl, te, date, n_sims=4000)
    print(f"  {len(slate)} joueurs, P(DD) de {100*slate.p_dd.min():.1f} % "
          f"à {100*slate.p_dd.max():.1f} %")
    check("la liste n'est pas vide", len(slate) > 20)
    check("les probabilités sont dans [0,1]",
          bool((slate.p_dd >= 0).all() and (slate.p_dd <= 1).all()))
    check("chaque joueur n'apparaît qu'une fois",
          slate["player_id"].is_unique)
    check("les minutes prévues sont plausibles",
          bool((slate.minutes_prevues > 0).all()
               and (slate.minutes_prevues < 48).all()))

    print("\n### 2. Falsifier le futur ne change pas la liste")
    faux = pl.copy()
    fut = faux["game_date"] > date
    faux.loc[fut, "minutes"] = np.clip(faux.loc[fut, "minutes"] * 0.3, 0, 48)
    for c in config.CATEGORIES:
        faux.loc[fut, c] = faux.loc[fut, c] * 4.0
    te_faux = te.copy()
    futt = te_faux["game_date"] > date
    te_faux.loc[futt, "fga"] = te_faux.loc[futt, "fga"] * 1.6

    slate2 = pipeline.predict_slate(faux, te_faux, date, n_sims=4000)
    k = ["player_id", "game_id"]
    a = slate.set_index(k)[["p_dd", "minutes_prevues", "sigma"]]
    b = slate2.set_index(k)[["p_dd", "minutes_prevues", "sigma"]]
    check("mêmes joueurs dans la liste", set(a.index) == set(b.index))
    ecart = float((a - b.reindex(a.index)).abs().max().max())
    print(f"  écart maximal sur P(DD), minutes et sigma : {ecart:.10f}")
    check(f"aucune fuite temporelle ({ecart:.2e})", ecart < 1e-9)

    print("\n### 3. Ajouter des saisons futures ne change rien")
    pl3 = pl.copy()
    ajout = pl[pl["season"] == "S2"].copy()
    ajout["season"] = "S3"
    ajout["game_date"] = ajout["game_date"] + pd.Timedelta(days=400)
    ajout["game_id"] = ajout["game_id"] + "-S3"
    slate3 = pipeline.predict_slate(pd.concat([pl3, ajout]), te, date,
                                    n_sims=4000)
    c3 = slate3.set_index(k)[["p_dd"]]
    ecart3 = float((a[["p_dd"]] - c3.reindex(a.index)).abs().max().max())
    print(f"  écart maximal sur P(DD) : {ecart3:.10f}")
    check(f"une saison future n'influence pas la soirée ({ecart3:.2e})",
          ecart3 < 1e-9)

    print("\n### 4. La copule donne plus que l'indépendance")
    print(f"  P(DD) moyen : copule {100*slate.p_dd.mean():.2f} % | "
          f"indépendance {100*slate.p_dd_indep.mean():.2f} %")
    check("la copule majore l'indépendance en moyenne",
          slate.p_dd.mean() >= slate.p_dd_indep.mean())

    print("\n### 5. La disponibilité est tirée dans le Monte-Carlo")
    # Trois cobayes parmi les joueurs à P(DD) non négligeable.
    cibles = slate[slate.p_dd > 0.15]["player_id"].tolist()[:3]
    check("assez de joueurs pour le scénario", len(cibles) == 3)
    avail = pd.DataFrame({
        "player_id": cibles,
        "status": ["OUT", "QUESTIONABLE", "PROBABLE"],
    })
    slate_av = pipeline.predict_slate(pl, te, date, n_sims=4000,
                                      availability=avail)
    a0 = slate.set_index("player_id")
    a1 = slate_av.set_index("player_id")

    for pid, st in zip(cibles, avail["status"]):
        cible_p = config.AVAILABILITY_P_PLAY[st]
        base, apres = float(a0.loc[pid, "p_dd"]), float(a1.loc[pid, "p_dd"])
        ratio = apres / max(base, 1e-9)
        print(f"  {st:<13} P(DD) {100*base:5.1f} % -> {100*apres:5.1f} %  "
              f"(ratio {ratio:.2f}, attendu ~{cible_p:.2f})")
        check(f"{st} : le ratio suit P(joue) à 0,10 près",
              abs(ratio - cible_p) < 0.10)

    autres = [p for p in a0.index if p not in cibles]
    ecart_autres = float((a0.loc[autres, "p_dd"]
                          - a1.loc[autres, "p_dd"]).abs().max())
    print(f"  écart max sur les joueurs SANS statut : {100*ecart_autres:.2f} pt")
    # Exactement zéro, pas « du bruit » : la disponibilité est tirée sur un
    # générateur séparé, le flux principal est identique dans les deux runs.
    check("les joueurs sans statut ne bougent pas d'un bit",
          ecart_autres < 1e-12)

    # P(DD | joue) (amendement du 03/10/2026 : pari remboursé si le joueur ne
    # joue pas). Vérité connue par construction : mêmes tirages de minutes et
    # de copule, minutes non annulées -> exactement le P(DD) du même joueur
    # calculé SANS rapport d'absence.
    for pid, st in zip(cibles, avail["status"]):
        check(f"{st} : P(DD | joue) = P(DD) sans rapport, au bit près",
              abs(float(a1.loc[pid, "p_dd_joue"]) - float(a0.loc[pid, "p_dd"])) < 1e-12)
    check("sans statut : P(DD | joue) = P(DD), au bit près",
          float((a1.loc[autres, "p_dd_joue"] - a1.loc[autres, "p_dd"]).abs().max()) < 1e-12)
    check("sans aucun rapport : P(DD | joue) = P(DD) partout",
          float((slate["p_dd_joue"] - slate["p_dd"]).abs().max()) < 1e-12)

    # Sans rapport, le flux aléatoire doit être identique à avant : le
    # branchement ne change pas une virgule des sorties historiques.
    slate_vide = pipeline.predict_slate(pl, te, date, n_sims=4000,
                                        availability=pd.DataFrame())
    check("availability vide == comportement d'avant le branchement, au bit près",
          float((slate.p_dd - slate_vide.p_dd).abs().max()) < 1e-12)

    # Test de fuite, availability comprise : falsifier le futur ne change rien.
    slate_av2 = pipeline.predict_slate(faux, te_faux, date, n_sims=4000,
                                       availability=avail)
    ecart_fuite = float((a1["p_dd"]
                         - slate_av2.set_index("player_id")["p_dd"]).abs().max())
    print(f"  fuite avec availability : {ecart_fuite:.10f}")
    check("aucune fuite temporelle avec availability", ecart_fuite < 1e-9)

    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
