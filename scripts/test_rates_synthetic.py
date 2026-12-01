"""Validation du module `rates` sur données synthétiques à vérité connue.

Quatre questions :
1. Les taux par possession vrais sont-ils retrouvés ?
2. Le shrinkage protège-t-il le début de saison sans écraser un joueur qui a
   réellement changé de niveau ?
3. Le facteur de rebonds adverse est-il retrouvé et correctement appliqué ?
4. Aucune information du futur n'entre-t-elle dans les taux ?

Aucun accès réseau, aucun accès à la base.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.rates import player_rates as R

N_JOUEURS = 40
N_MATCHS = 82
POSS_PAR_MATCH = 55.0


def simuler(seed: int = 606) -> tuple[pd.DataFrame, dict]:
    """Chaque joueur a des taux vrais par possession, constants sur S1 et S2,
    SAUF un joueur promu dont le taux de points double en S2.
    """
    rng = np.random.default_rng(seed)
    vrais = {}
    for p in range(N_JOUEURS):
        vrais[p] = {"pts": float(rng.uniform(0.10, 0.35)),
                    "reb": float(rng.uniform(0.04, 0.16)),
                    "ast": float(rng.uniform(0.02, 0.12))}

    lignes = []
    for season in ("S1", "S2"):
        for g in range(N_MATCHS):
            for p in range(N_JOUEURS):
                poss = float(rng.normal(POSS_PAR_MATCH, 8.0))
                poss = max(poss, 5.0)
                t = dict(vrais[p])
                if season == "S2" and p == 0:
                    t["pts"] *= 2.0          # promotion franche
                ligne = {
                    "player_id": p, "team_id": p % 5, "season": season,
                    "game_id": f"{season}-{g}-{p%5}",
                    "game_date": (pd.Timestamp("2024-10-01")
                                  + pd.Timedelta(days=2 * g)
                                  + pd.Timedelta(days=400 if season == "S2" else 0)),
                    "poss": poss,
                }
                for c in config.CATEGORIES:
                    ligne[c] = float(rng.poisson(t[c] * poss))
                lignes.append(ligne)
    return pd.DataFrame(lignes), vrais


def main() -> None:
    df, vrais = simuler()
    print(f"{len(df)} lignes, {N_JOUEURS} joueurs, 2 saisons")

    wf = R.walk_forward_rates(df, "S2")
    print(f"K estimé par catégorie : "
          + ", ".join(f"{c}={wf.attrs['K'][c]:.0f}" for c in config.CATEGORIES))

    # --- 1. Les taux vrais sont-ils retrouvés en fin de saison ? -----------
    fin = wf.sort_values("game_date").groupby("player_id").tail(10)
    print("\n1. Taux estimés en fin de S2 vs vérité")
    for c in config.CATEGORIES:
        est = fin.groupby("player_id")[f"taux_{c}"].mean()
        vr = pd.Series({p: vrais[p][c] for p in range(N_JOUEURS)})
        vr[0] = vrais[0][c] * 2.0 if c == "pts" else vr[0]
        corr = float(est.corr(vr))
        err = float((est - vr).abs().mean())
        print(f"   {c} : corrélation {corr:+.3f}, erreur absolue moyenne {err:.4f}")
        assert corr > 0.90, f"taux {c} mal retrouvés (r={corr:.3f})."

    # --- 2. Shrinkage : début vs fin, et joueur promu ----------------------
    prem = wf.sort_values("game_date").groupby("player_id").head(1)
    ecart_debut = float((prem["taux_pts"] - prem["prior_pts"]).abs().mean())
    ecart_fin = float((fin["taux_pts"] - fin["prior_pts"]).abs().mean())
    print(f"\n2. écart au prior : {ecart_debut:.5f} au 1er match, "
          f"{ecart_fin:.5f} sur les 10 derniers")
    assert ecart_debut < ecart_fin, (
        "le shrinkage n'agit pas : le taux s'écarte autant du prior au premier "
        "match qu'en fin de saison.")

    promu = wf[wf["player_id"] == 0].sort_values("game_date")
    t_debut = float(promu["taux_pts"].iloc[0])
    t_fin = float(promu["taux_pts"].tail(10).mean())
    vrai_fin = vrais[0]["pts"] * 2.0
    print(f"   joueur promu : taux {t_debut:.4f} au départ -> {t_fin:.4f} "
          f"en fin (vrai {vrai_fin:.4f})")
    assert t_fin > t_debut * 1.3, (
        "le shrinkage écrase une promotion réelle : le taux ne rattrape pas.")

    # --- 3. Facteur de rebonds adverse -------------------------------------
    # Deux équipes concèdent volontairement beaucoup / peu de rebonds.
    tg, gp = _team_data()
    fac = R.opponent_rebound_factor(tg, gp, "S2")
    der = fac.sort_values("game_date").groupby("team_id").tail(5)
    moy = der.groupby("team_id")["facteur_reb"].mean()
    print(f"\n3. facteur adverse estimé : généreuse={moy.loc[0]:.3f}, "
          f"avare={moy.loc[1]:.3f}, neutres={moy.loc[2:].mean():.3f}")
    assert moy.loc[0] > 1.05, "l'équipe généreuse n'est pas détectée."
    assert moy.loc[1] < 0.95, "l'équipe avare n'est pas détectée."

    # --- 4. Aucune fuite du futur ------------------------------------------
    coupure = df[df["season"] == "S2"]["game_date"].quantile(0.5)
    faux = df.copy()
    fut = faux["game_date"] > coupure
    for c in config.CATEGORIES:
        faux.loc[fut, c] = faux.loc[fut, c] * 5.0
    wf2 = R.walk_forward_rates(faux, "S2")
    k = ["player_id", "game_id"]
    a = wf[wf["game_date"] <= coupure].set_index(k)["taux_pts"]
    b = wf2[wf2["game_date"] <= coupure].set_index(k)["taux_pts"]
    fuite = float((a - b.reindex(a.index)).abs().max())
    print(f"\n4. écart max sur les taux passés après falsification du futur : "
          f"{fuite:.10f}")
    assert fuite < 1e-9, f"fuite temporelle dans les taux ({fuite:.6f})."

    print("\nTous les tests sont passés.")


def _team_data(seed: int = 707) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cinq équipes ; la 0 concède beaucoup de rebonds, la 1 très peu."""
    rng = np.random.default_rng(seed)
    concede = {0: 52.0, 1: 38.0, 2: 45.0, 3: 45.0, 4: 45.0}
    lignes, gid = [], 0
    for g in range(60):
        for a in range(5):
            for b in range(5):
                if a >= b:
                    continue
                gid += 1
                for t, adv in ((a, b), (b, a)):
                    # `reb` de cette équipe = ce que l'ADVERSAIRE concède
                    lignes.append({
                        "season": "S2", "season_type": "RS",
                        "game_id": f"T{gid}",
                        "game_date": pd.Timestamp("2025-10-01")
                        + pd.Timedelta(days=g),
                        "team_id": t, "minutes": 240.0,
                        "reb": float(rng.poisson(concede[adv])),
                        "fga": 88.0, "fta": 22.0, "tov": 14.0, "oreb": 10.0,
                    })
    tg = pd.DataFrame(lignes)
    gp = tg.groupby("game_id", as_index=False).agg(pace=("fga", "size"))
    gp["pace"] = 100.0
    return tg, gp


if __name__ == "__main__":
    main()
