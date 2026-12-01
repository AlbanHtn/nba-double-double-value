"""Test de bout en bout sur données simulées à dépendance connue.

Objectif : vérifier que le pipeline mesure ce qu'il prétend mesurer, avant de
lui faire confiance sur données réelles.

Générateur : 400 joueurs x 70 matchs. Les minutes varient autour d'une moyenne
propre au joueur ; les taux par minute sont fixes. TOUTE la dépendance passe
donc par les minutes, par construction, plus un résiduel injecté à volonté.

Attendu :
  - scénario A (rho=0)   : delta inconditionnel > 0, delta conditionnel ~ 0
  - scénario B (rho=0.15): delta conditionnel nettement > 0
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue.analysis import exp0_dependence as exp0

RNG = np.random.default_rng(7)


def simulate(n_players=400, n_games=70, rho_resid=0.0) -> pd.DataFrame:
    rows = []
    for pid in range(n_players):
        mu_min = RNG.uniform(14, 36)
        sd_min = RNG.uniform(3.5, 6.0)
        # taux par minute, corrélés entre eux d'un joueur à l'autre
        # (hétérogénéité inter-joueurs : le confondeur qu'on veut neutraliser)
        skill = RNG.normal(0, 1)
        r_pts = np.exp(RNG.normal(-1.15 + 0.25 * skill, 0.28))
        r_reb = np.exp(RNG.normal(-2.15 + 0.30 * skill, 0.45))
        r_ast = np.exp(RNG.normal(-2.60 + 0.30 * skill, 0.55))

        mins = np.clip(RNG.normal(mu_min, sd_min, n_games), 1, 48)

        # résiduel corrélé partagé (chaleur du soir), hors minutes
        z = RNG.multivariate_normal(
            [0, 0, 0],
            [[1, rho_resid, rho_resid], [rho_resid, 1, rho_resid],
             [rho_resid, rho_resid, 1]],
            size=n_games,
        )
        mult = np.exp(0.22 * z)

        pts = RNG.poisson(mins * r_pts * mult[:, 0])
        reb = RNG.poisson(mins * r_reb * mult[:, 1])
        ast = RNG.poisson(mins * r_ast * mult[:, 2])

        for g in range(n_games):
            rows.append({
                "player_id": pid, "season": "SIM", "game_id": f"{pid}-{g}",
                "player_name": f"P{pid}", "minutes": float(mins[g]),
                "pts": int(pts[g]), "reb": int(reb[g]), "ast": int(ast[g]),
            })

    df = pd.DataFrame(rows)
    df["f_pts"] = (df["pts"] >= 10).astype(int)
    df["f_reb"] = (df["reb"] >= 10).astype(int)
    df["f_ast"] = (df["ast"] >= 10).astype(int)
    df["f_dd"] = ((df["f_pts"] + df["f_reb"] + df["f_ast"]) >= 2).astype(int)
    return df


def scenario(name: str, rho: float) -> None:
    df = simulate(rho_resid=rho)
    res = exp0.run(df)
    v = res["verdict"]
    ece = res["ece"].set_index("cat")["ece_pp"].to_dict()
    print(f"\n### {name} (rho résiduel = {rho})")
    print(f"  ECE marginales (pts/reb/ast) : "
          f"{ece['pts']:.2f} / {ece['reb']:.2f} / {ece['ast']:.2f} pts")
    print(f"  delta inconditionnel         : {v['delta_uncond_pp']:+.2f} pts")
    print(f"  delta conditionnel minutes   : {v['delta_cond_pp']:+.2f} pts")
    print(f"  part expliquée par minutes   : {v['share_explained_by_minutes']:.1%}")
    print(f"  verdict                      : {'POURSUIVRE' if v['passes'] else 'KILL'}")
    print(res["residual_corr"].query("group == 'ALL'").to_string(index=False))


if __name__ == "__main__":
    scenario("A — dépendance uniquement via les minutes", 0.0)
    scenario("B — dépendance résiduelle injectée", 0.15)
