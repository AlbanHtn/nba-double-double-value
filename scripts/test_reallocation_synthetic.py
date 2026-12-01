"""Validation de la réallocation des minutes, sur vérité connue.

Cinq questions :
1. Sans absent, le modèle laisse-t-il les minutes intactes ? (il ne doit RIEN
   faire quand il n'y a rien à redistribuer)
2. Les minutes libérées sont-elles conservées ? (somme d'équipe préservée)
3. L'affinité d'archétype fonctionne-t-elle : un pivot absorbe-t-il les minutes
   d'un pivot plutôt que celles d'un meneur ?
4. `fit_alpha_beta` retrouve-t-il un alpha imposé par construction ?
5. Le plafond empêche-t-il un joueur d'exploser à 48 minutes ?

Aucun accès réseau, aucun accès à la base.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.minutes import reallocation as RA


def check(label, cond):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    assert cond, label


def effectif(present, base, arch, gid="G1", tid=1):
    return pd.DataFrame({"game_id": gid, "team_id": tid,
                         "player_id": range(len(base)), "present": present,
                         "baseline": base, "archetype": arch})


def main() -> None:
    print("### 1. Aucun absent -> aucune modification")
    e = effectif([True] * 5, [30.0, 28.0, 26.0, 24.0, 22.0],
                 ["big", "big", "wing", "wing", "playmaker"])
    r = RA.apply_reallocation(e, alpha=0.6, beta=1.0)
    check("les minutes sont inchangées",
          bool(np.allclose(r["minutes_realloc"], r["baseline"])))
    check("la vacance est nulle", float(r["vacance"].iloc[0]) == 0.0)

    print("\n### 2. Les minutes libérées sont conservées")
    e = effectif([False, True, True, True, True],
                 [30.0, 28.0, 26.0, 24.0, 22.0],
                 ["big", "big", "wing", "wing", "playmaker"])
    r = RA.apply_reallocation(e, alpha=1.0, beta=0.0)
    ajoute = float((r["minutes_realloc"] - r["baseline"])[r["present"]].sum())
    print(f"  vacance {r['vacance'].iloc[0]:.1f} min, redistribuée "
          f"{ajoute:.1f} min")
    check("avec alpha=1, toute la vacance est redistribuée",
          abs(ajoute - 30.0) < 1e-9)

    r2 = RA.apply_reallocation(e, alpha=0.5, beta=0.0)
    ajoute2 = float((r2["minutes_realloc"] - r2["baseline"])[r2["present"]].sum())
    check(f"avec alpha=0,5, la moitié l'est ({ajoute2:.1f} min)",
          abs(ajoute2 - 15.0) < 1e-9)

    print("\n### 3. L'affinité d'archétype dirige la redistribution")
    # un pivot absent ; un pivot et un meneur de baseline IDENTIQUE présents
    e = effectif([False, True, True], [30.0, 20.0, 20.0],
                 ["big", "big", "playmaker"])
    sans = RA.apply_reallocation(e, alpha=1.0, beta=0.0)
    avec = RA.apply_reallocation(e, alpha=1.0, beta=4.0)
    g_sans = (sans["minutes_realloc"] - sans["baseline"]).to_numpy()
    g_avec = (avec["minutes_realloc"] - avec["baseline"]).to_numpy()
    print(f"  beta=0 : pivot +{g_sans[1]:.1f}, meneur +{g_sans[2]:.1f}")
    print(f"  beta=4 : pivot +{g_avec[1]:.1f}, meneur +{g_avec[2]:.1f}")
    check("sans affinité, partage égal à baseline égale",
          abs(g_sans[1] - g_sans[2]) < 1e-9)
    check("avec affinité, le pivot absorbe davantage", g_avec[1] > g_avec[2] + 5)

    print("\n### 4. fit_alpha_beta retrouve un alpha imposé")
    rng = np.random.default_rng(31)
    ALPHA, BETA = 0.65, 1.0
    lignes = []
    for m in range(700):
        n = 9
        base = rng.uniform(10, 32, n)
        arch = rng.choice(["big", "wing", "playmaker"], n)
        pres = rng.uniform(size=n) > 0.18
        pres[0] = True                       # au moins un présent
        V = float(base[~pres].sum())
        mins = base.copy()
        if V > 0 and pres.any():
            vpa = {}
            for a, b in zip(arch[~pres], base[~pres]):
                vpa[a] = vpa.get(a, 0.0) + b
            aff = np.array([vpa.get(a, 0.0) / V for a in arch[pres]])
            parts = RA._parts(base[pres], aff, BETA)
            mins[pres] = base[pres] + ALPHA * parts * V
        mins = mins + rng.normal(0, 2.5, n)
        for i in range(n):
            lignes.append({"game_id": f"G{m}", "team_id": 1, "player_id": i,
                           "present": bool(pres[i]), "baseline": base[i],
                           "archetype": arch[i], "minutes": mins[i]})
    passe = pd.DataFrame(lignes)
    a_est, b_est, mode_est = RA.fit_alpha_beta(passe)
    print(f"  alpha estimé {a_est:.3f} (vrai {ALPHA}) | beta estimé {b_est} "
          f"(vrai {BETA}) | mode {mode_est} (vrai marge)")
    check(f"alpha retrouvé à 0,08 près", abs(a_est - ALPHA) < 0.08)
    check("beta retrouvé dans la bonne région", b_est in (0.5, 1.0, 2.0))
    check("le mode de pondération est retrouvé", mode_est == "marge")

    print("\n### 5. Effectif construit sur les absences DÉCLARÉES")
    jour = pd.Timestamp("2026-04-12")
    jeux = pd.DataFrame([
        # équipe 1 : trois joueurs alignés
        {"game_id": "G1", "team_id": 1, "player_id": 10, "minutes": 30.0},
        {"game_id": "G1", "team_id": 1, "player_id": 11, "minutes": 22.0},
        {"game_id": "G1", "team_id": 1, "player_id": 12, "minutes": 18.0},
    ]).assign(game_date=jour)
    rapport = pd.DataFrame({
        "game_date": [jour] * 4,
        "player_id": [13, 14, 15, 11],
        "status": ["OUT", "DOUBTFUL", "QUESTIONABLE", "DOUBTFUL"],
        "captured_at": [pd.Timestamp("2026-04-12 17:00")] * 4,
    })
    # 13, 14, 15 n'ont pas joué ; 11 était doubtful mais a joué.
    hist = pd.concat([jeux, pd.DataFrame([
        {"game_id": "G0", "team_id": 1, "player_id": p, "minutes": 15.0,
         "game_date": jour - pd.Timedelta(days=2)} for p in (13, 14, 15)])])
    eff = RA.rosters_from_availability(hist, rapport)
    e1 = eff[eff["game_id"] == "G1"].set_index("player_id")["present"].to_dict()
    print(f"  effectif G1 : {e1}")
    check("les trois joueurs alignés sont présents",
          all(e1.get(p) is True for p in (10, 11, 12)))
    check("le joueur OUT est absent", e1.get(13) is False)
    check("le joueur DOUBTFUL qui n'a pas joué est absent", e1.get(14) is False)
    check("le QUESTIONABLE n'est PAS compté comme absent (38,9 % jouent)",
          15 not in e1)
    check("le DOUBTFUL qui a finalement joué est présent — le box score tranche",
          e1.get(11) is True)

    vide = RA.rosters_from_availability(
        hist, rapport.iloc[0:0])
    check("sans rapport, seuls les joueurs alignés composent l'effectif",
          len(vide[vide["game_id"] == "G1"]) == 3)

    print("\n### 6. Le plafond tient")
    e = effectif([False, False, False, True], [34.0, 30.0, 28.0, 30.0],
                 ["big", "big", "big", "big"])
    r = RA.apply_reallocation(e, alpha=1.0, beta=4.0)
    m = float(r.loc[r["present"], "minutes_realloc"].iloc[0])
    print(f"  seul joueur présent, vacance 92 min -> {m:.1f} min")
    check(f"plafonné à {config.REALLOC_MINUTES_MAX}",
          abs(m - config.REALLOC_MINUTES_MAX) < 1e-9)

    print("\n### 7. La rotation ne déborde pas d'une saison sur l'autre")
    # X joue toute la saison S1 avec l'équipe 1, puis la quitte. Aux premiers
    # matchs de S2, il n'est PAS dans la rotation : team_id est stable d'une
    # saison à l'autre, les rosters non (stats-pieges.md, scoping saison).
    lignes = []
    for s, decal in (("S1", 0), ("S2", 200)):
        for k in range(12):
            date = pd.Timestamp("2024-10-01") + pd.Timedelta(days=decal + 2 * k)
            joueurs = ["X", "Y"] if s == "S1" else ["Y", "Z"]
            for p in joueurs:
                lignes.append({"season": s, "game_id": f"{s}-{k}", "team_id": 1,
                               "game_date": date, "player_id": p, "minutes": 25.0})
    rot = RA.rotation_membres(pd.DataFrame(lignes))
    debut_s2 = rot[rot["game_id"].isin(["S2-1", "S2-2", "S2-3"])]
    check("X (parti) absent de la rotation des premiers matchs de S2",
          "X" not in set(debut_s2["player_id"]))
    check("Y (resté) bien dans la rotation de S2", "Y" in set(debut_s2["player_id"]))
    check("1er match de S2 : aucune rotation (rien d'antérieur dans la saison)",
          "S2-0" not in set(rot["game_id"]))

    print("\n### 8. Soirée à venir : rotation et bonus (audit M5, étape 2)")
    lignes = []
    for k in range(12):
        date = pd.Timestamp("2025-10-01") + pd.Timedelta(days=2 * k)
        for p, m in ((1, 20.0), (2, 10.0), (3, 12.0)) + (((4, 5.0),) if k < 2 else ()):
            lignes.append({"season": "S", "game_id": f"G{k}", "team_id": 7,
                           "game_date": date, "player_id": p, "minutes": m})
    hist = pd.DataFrame(lignes)
    soir = pd.Timestamp("2025-10-30")
    rot_soir = RA.rotation_avant(hist, soir, "S", [7])
    check("rotation du soir = {1, 2, 3} (4 n'a joué que 2 des 10 derniers)",
          rot_soir[7] == {1, 2, 3})
    # Valeurs sous les deux plafonds (NBA 42, WNBA 39) : le plafond ne doit pas
    # intervenir ici, il a son propre test (§6).
    base = {1: 20.0, 2: 10.0, 3: 12.0}
    arch = {1: "big", 2: "big", 3: "wing"}
    equipe_de = {2: 7, 3: 7}                       # roster de la carte : 2 et 3
    rapport = pd.DataFrame({"player_id": [1], "status": ["OUT"],
                            "captured_at": [pd.Timestamp("2025-10-30 17:00")]})
    b0 = RA.bonus_pregame(rot_soir, base, equipe_de, rapport, arch, 1.0, 0.0, "baseline")
    print(f"  beta = 0 : bonus 2 = {b0[2]:.2f}, 3 = {b0[3]:.2f} (attendu 9,09 / 10,91)")
    check("beta = 0 : vacance de 20 répartie au prorata des baselines",
          abs(b0[2] - 20 * 10 / 22) < 1e-9 and abs(b0[3] - 20 * 12 / 22) < 1e-9)
    b2 = RA.bonus_pregame(rot_soir, base, equipe_de, rapport, arch, 1.0, 2.0, "baseline")
    check("beta = 2 : le pivot remplaçant prend la part du même poste (14,29 / 5,71)",
          abs(b2[2] - 20 * 30 / 42) < 1e-9 and abs(b2[3] - 20 * 12 / 42) < 1e-9)
    check("sans rapport : aucun bonus",
          RA.bonus_pregame(rot_soir, base, equipe_de, None, arch, 1.0, 2.0) == {2: 0.0, 3: 0.0})
    hors = pd.DataFrame({"player_id": [4], "status": ["OUT"]})
    check("absent déclaré HORS rotation (4) : aucun bonus",
          RA.bonus_pregame(rot_soir, {**base, 4: 5.0}, equipe_de, hors, arch, 1.0, 2.0)
          == {2: 0.0, 3: 0.0})
    q = pd.DataFrame({"player_id": [1], "status": ["QUESTIONABLE"]})
    check("QUESTIONABLE n'est pas une absence (statuts OUT/DOUBTFUL)",
          RA.bonus_pregame(rot_soir, base, equipe_de, q, arch, 1.0, 2.0) == {2: 0.0, 3: 0.0})

    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
