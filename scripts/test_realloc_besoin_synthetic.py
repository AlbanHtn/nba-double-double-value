"""M5 étape 1 (`run_realloc_besoin.py`) : repérage des titulaires déclarés absents.

Vérité connue par construction, une équipe sur 15 soirées :
- A, pivot (big) à 32 min, déclaré OUT le soir 12, ne joue pas ;
- B, pivot à 20 min : signalé le soir 12 (même archétype) ;
- C, ailier (wing) à 30 min : non signalé (autre archétype) ;
- D, pivot de fond de banc à 4 min, déclaré OUT le soir 6 : pas un
  titulaire (moyenne < 26) -> rien n'est signalé ce soir-là ;
- E, pivot déclaré OUT le soir 13 sans avoir jamais joué : hors rotation
  -> rien ;
- le statut ne vaut que pour son soir : le soir 14, A rejoue, rien n'est signalé.
Aucun accès réseau ni base.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_realloc_besoin as RB


def check(label, cond):
    status = "OK" if cond else "FAIL"
    print(f"  [{status}] {label}")
    assert cond, label


def main() -> None:
    debut = pd.Timestamp("2025-10-21")
    rows, avail = [], []
    for k in range(15):
        date = debut + pd.Timedelta(days=2 * k)
        gid = f"G{k}"
        joueurs = {"A": 32.0, "B": 20.0, "C": 30.0, "D": 4.0}
        if k == 12:
            del joueurs["A"]
        if k == 6:
            del joueurs["D"]
        for nom, mins in joueurs.items():
            rows.append({"season": "S2", "game_date": date, "game_id": gid,
                         "team_id": 1, "player_id": nom, "minutes": mins,
                         "pts": 10, "reb": 5, "ast": 2})
    pg = pd.DataFrame(rows)
    avail = pd.DataFrame([
        {"game_date": debut + pd.Timedelta(days=24), "player_id": "A", "status": "OUT",
         "captured_at": debut + pd.Timedelta(days=24, hours=17)},
        {"game_date": debut + pd.Timedelta(days=12), "player_id": "D", "status": "OUT",
         "captured_at": debut + pd.Timedelta(days=12, hours=17)},
        {"game_date": debut + pd.Timedelta(days=26), "player_id": "E", "status": "OUT",
         "captured_at": debut + pd.Timedelta(days=26, hours=17)},
    ])
    arch = {"A": "big", "B": "big", "C": "wing", "D": "big", "E": "big"}

    print("\n### Titulaires déclarés absents")
    absents = RB.titulaires_absents(pg, avail, "S2", arch)
    print(absents.to_string(index=False))
    check("une seule absence de titulaire : A, soir 12", len(absents) == 1
          and absents.iloc[0]["game_id"] == "G12" and absents.iloc[0]["archetype"] == "big")

    res = pd.DataFrame([
        {"game_id": "G12", "team_id": 1, "player_id": "B", "archetype": "big"},
        {"game_id": "G12", "team_id": 1, "player_id": "C", "archetype": "wing"},
        {"game_id": "G6", "team_id": 1, "player_id": "B", "archetype": "big"},
        {"game_id": "G13", "team_id": 1, "player_id": "B", "archetype": "big"},
        {"game_id": "G14", "team_id": 1, "player_id": "B", "archetype": "big"},
    ])
    s = RB.signaler(res, absents).tolist()
    check("B signalé le soir 12 (même archétype)", s[0])
    check("C non signalé (autre archétype)", not s[1])
    check("fond de banc OUT (soir 6) : rien", not s[2])
    check("joueur hors rotation OUT (soir 13) : rien", not s[3])
    check("le statut ne déborde pas sur le soir suivant (14)", not s[4])

    print("\n### Étape 2 : réduction d'écart absolu, bootstrap apparié")
    import numpy as np
    g = np.random.default_rng(7)
    p_vrai = g.uniform(0.1, 0.5, 4000)
    y = (g.uniform(size=4000) < p_vrai).astype(float)
    grp = np.repeat(np.arange(100), 40)
    pb = p_vrai - 0.04                               # production : sous-estime de 4 pt
    e, lo, hi = RB.reduction_abs(y, pb, p_vrai - 0.01, grp)
    print(f"  r rapproche (4 -> 1 pt) : {100*e:+.2f} [{100*lo:+.2f} ; {100*hi:+.2f}]")
    check("r qui rapproche P de la vérité : réduction > 0, IC excluant 0", lo > 0)
    e, lo, hi = RB.reduction_abs(y, pb, p_vrai + 0.08, grp)
    print(f"  r qui déborde (+8 pt) : {100*e:+.2f} [{100*lo:+.2f} ; {100*hi:+.2f}]")
    check("r qui déborde : réduction négative, critère d'adoption (borne basse > 0) refusé",
          e < 0 and not lo > 0)
    # NB : sans dépassement possible, la réduction vaut exactement le
    # déplacement moyen de P et son IC est de largeur nulle (cas ci-dessus) :
    # la protection contre un faux gain vient du biais établi à l'étape 1 et
    # de la condition de calibration du segment, pas de cet IC.
    e, lo, hi = RB.reduction_abs(y, pb, pb, grp)
    check("r identique à la production : pas d'adoption (borne basse non > 0)", not lo > 0)
    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
