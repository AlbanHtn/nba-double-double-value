"""Validation du module `possessions` sur données synthétiques à vérité connue.

Trois questions, dans cet ordre :
1. La formule de possessions retrouve-t-elle un pace imposé par construction ?
2. Le modèle multiplicatif retrouve-t-il les identités de pace des équipes,
   et le shrinkage protège-t-il des premiers matchs bruités ?
3. Aucune information du futur n'entre-t-elle dans la prédiction ?

Aucun accès réseau, aucun accès à la base.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.possessions import pace as P

N_TEAMS = 10
N_TOURS = 8               # chaque équipe rencontre chaque autre N_TOURS fois
PACE_LIGUE = 100.0
PACE_SPREAD = 6.0         # écart-type des identités d'équipe
BRUIT_MATCH = 4.0         # bruit propre au match


def simuler(seed: int = 31) -> tuple[pd.DataFrame, dict]:
    """Chaque équipe a une identité de pace connue. Le pace d'un match vaut
    `identite_A + identite_B - PACE_LIGUE` (forme additive, que la forme
    multiplicative du module doit approcher au premier ordre), plus du bruit.
    """
    rng = np.random.default_rng(seed)
    ident = {t: PACE_LIGUE + rng.normal(0, PACE_SPREAD) for t in range(N_TEAMS)}

    lignes, gid, jour = [], 0, 0
    for _ in range(N_TOURS):
        for a in range(N_TEAMS):
            for b in range(a + 1, N_TEAMS):
                jour += 1
                vrai = ident[a] + ident[b] - PACE_LIGUE
                observe = vrai + rng.normal(0, BRUIT_MATCH)
                # On fabrique des box scores cohérents avec ce pace : la
                # formule doit le retrouver exactement.
                poss = observe               # 48 min de jeu -> pace == poss
                for t in (a, b):
                    fta = float(rng.integers(10, 30))
                    tov = float(rng.integers(8, 20))
                    oreb = float(rng.integers(5, 15))
                    fga = poss - config.POSS_FTA_COEF * fta - tov + oreb
                    lignes.append({
                        "season": "S1", "season_type": "RS",
                        "game_id": f"G{gid}", "game_date":
                            pd.Timestamp("2025-10-01") + pd.Timedelta(days=jour),
                        "team_id": t, "minutes": 240.0,
                        "fga": fga, "fta": fta, "tov": tov, "oreb": oreb,
                    })
                gid += 1
    return pd.DataFrame(lignes), ident


def main() -> None:
    tg, ident = simuler()
    print(f"{len(tg)} lignes équipe-match, {tg.game_id.nunique()} matchs, "
          f"{N_TEAMS} équipes")

    # --- 1. La formule retrouve-t-elle le pace imposé ? --------------------
    gp = P.game_pace(tg)
    attendu = tg.groupby("game_id").apply(
        lambda g: g["fga"].iloc[0] - g["oreb"].iloc[0] + g["tov"].iloc[0]
        + config.POSS_FTA_COEF * g["fta"].iloc[0], include_groups=False)
    ecart = float((gp.set_index("game_id")["pace"] - attendu).abs().max())
    print(f"\n1. écart max entre pace calculé et pace imposé : {ecart:.10f}")
    assert ecart < 1e-9, f"la formule de possessions ne retrouve pas le pace ({ecart})."

    # --- 2. Les identités d'équipe sont-elles retrouvées ? -----------------
    wf = P.walk_forward_pace(tg, "S1")
    fin = wf.sort_values("game_date").groupby("team_id").tail(5)
    est = fin.groupby("team_id")["team_rating"].mean()
    vrai = pd.Series(ident)
    corr = float(est.corr(vrai))
    err = float((est - vrai).abs().mean())
    print(f"2. corrélation rating estimé / identité vraie : {corr:+.3f}")
    print(f"   erreur absolue moyenne : {err:.2f} pace")
    assert corr > 0.85, f"les identités de pace ne sont pas retrouvées (r={corr:.3f})."

    def rmse(a, b):
        return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

    r_ligue = rmse(wf["pace"], wf["pace_ligue"])
    r_mult = rmse(wf["pace"], wf["pace_prevu"])
    print(f"   RMSE moyenne de ligue : {r_ligue:.3f}")
    print(f"   RMSE multiplicatif    : {r_mult:.3f}")
    assert r_mult < r_ligue, (
        "le modèle multiplicatif ne bat pas la moyenne de ligue alors que les "
        "équipes ont des identités de pace par construction."
    )

    # Le shrinkage doit tirer vers la ligue quand on a peu de matchs.
    tot = wf.sort_values(["team_id", "game_date"])
    debut = tot.groupby("team_id").head(2)
    ecart_debut = float((debut["team_rating"] - debut["pace_ligue"]).abs().mean())
    ecart_fin = float((fin["team_rating"] - fin["pace_ligue"]).abs().mean())
    print(f"   écart au pace de ligue : {ecart_debut:.2f} aux 2 premiers matchs, "
          f"{ecart_fin:.2f} aux 5 derniers")
    assert ecart_debut < ecart_fin, (
        "le shrinkage ne protège pas le début de saison : le rating s'écarte "
        "autant de la ligue avec 1 match qu'avec 70."
    )

    # --- 3. Aucune fuite du futur ------------------------------------------
    coupure = tg["game_date"].quantile(0.5)
    faux = tg.copy()
    fut = faux["game_date"] > coupure
    faux.loc[fut, "fga"] = faux.loc[fut, "fga"] * 2.0
    wf2 = P.walk_forward_pace(faux, "S1")
    k = ["game_id", "team_id"]
    a = wf[wf["game_date"] <= coupure].set_index(k)["pace_prevu"]
    b = wf2[wf2["game_date"] <= coupure].set_index(k)["pace_prevu"]
    fuite = float((a - b.reindex(a.index)).abs().max())
    print(f"3. écart max sur les prédictions passées après falsification du "
          f"futur : {fuite:.10f}")
    assert fuite < 1e-9, f"fuite temporelle dans le pace ({fuite:.4f})."

    # --- 4. Le passage aux possessions joueur conserve l'échelle -----------
    mn = np.array([12.0, 24.0, 36.0])
    sd = np.array([4.0, 6.0, 5.0])
    pc = np.array([100.0, 100.0, 100.0])
    poss, s_poss = P.player_possessions(mn, sd, pc)
    assert np.allclose(poss, mn * 100.0 / 48.0), "échelle des possessions fausse."
    assert np.allclose(s_poss / poss, sd / mn), (
        "le coefficient de variation doit être conservé par un changement "
        "d'échelle pur."
    )
    print("4. changement d'échelle minutes -> possessions : coefficient de "
          "variation conservé")

    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
