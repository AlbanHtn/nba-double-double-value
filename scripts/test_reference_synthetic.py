"""Base de référence (`analysis/reference.py`), vérité connue par construction.

Un joueur simulé dont PTS, REB, AST, BLK ~ Poisson(taux × minutes) : la
probabilité de DD à m minutes se calcule exactement. Questions :
1. stats @ X min = taux par minute × X ;
2. le logit retrouve P(DD | 30 min) ; la colonne `dd_distrib` retrouve
   E[P(DD | m)] pour m ~ N(30, 6), la seule comparable à P(DD | joue) ;
3. le DD officiel (avec BLK) est ≥ au DD étroit, et le dépasse pour un contreur ;
4. la ligne PONDÉRÉE applique exactement les poids N = 1, N−1 = decay ;
5. recherche de nom accentuée (« Jokic » -> « Nikola Jokić »), ambiguïté refusée ;
6. minutes nulles exclues ; alerte d'extrapolation hors de la plage du joueur.
Aucun accès réseau ni base.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.analysis import reference as RF

TAUX = {"pts": 0.55, "reb": 0.36, "ast": 0.12, "stl": 0.02, "blk": 0.0}


def check(label, cond):
    status = "OK" if cond else "FAIL"
    print(f"  [{status}] {label}")
    assert cond, label


def p_dd(m: float, taux: dict) -> float:
    """P(au moins 2 de pts/reb/ast >= 10), Poisson indépendants, à m minutes."""
    q = [stats.poisson.sf(9, taux[c] * m) for c in ("pts", "reb", "ast")]
    a, b, c = q
    return a * b + a * c + b * c - 2 * a * b * c


def joueur(rng, pid, nom, saison, n, taux, m_lo=15, m_hi=40):
    mins = rng.uniform(m_lo, m_hi, n)
    d = {"season": saison, "player_id": pid, "player_name": nom,
         "game_id": [f"{saison}-{pid}-{k}" for k in range(n)], "minutes": mins}
    for c, t in taux.items():
        d[c] = rng.poisson(t * mins)
    return pd.DataFrame(d)


def main() -> None:
    rng = np.random.default_rng(11)
    s_prec, s_n = config.REFERENCE_SEASONS[-2], config.REFERENCE_SEASONS[-1]
    gl = pd.concat([joueur(rng, 1, "Nikola Jokić", s_n, 6000, TAUX),
                    joueur(rng, 1, "Nikola Jokić", s_prec, 300, TAUX, 5, 12),
                    joueur(rng, 2, "Contreur Test", s_n, 3000,
                           {**TAUX, "blk": 0.30, "ast": 0.02}),
                    joueur(rng, 3, "Nikola Autre", s_n, 50, TAUX)], ignore_index=True)
    gl.loc[0, "minutes"] = 0.0

    print("\n### 1-2. Stats @ 30 min, logit, distribution de minutes")
    nom, tab, alertes = RF.projeter(gl, "jokic", 30, s_n, sigma=6.0)
    ligne = tab.loc[s_n]
    print(tab[["gp", "pts@min", "dd_fenetre", "dd_logit", "dd_distrib"]].round(3).to_string())
    check(f"nom accentué retrouvé ({nom})", nom == "Nikola Jokić")
    check("minutes nulles exclues", ligne["gp"] == 5999)
    check("pts @ 30 = taux × 30 (à 2 % près)", abs(ligne["pts@min"] / (0.55 * 30) - 1) < 0.02)
    vrai30 = p_dd(30, TAUX)
    check(f"logit ≈ P(DD | 30 min) vraie {vrai30:.3f} (à 3 pt)",
          abs(ligne["dd_logit"] - vrai30) < 0.03)
    grille = np.linspace(0, 60, 1201)
    poids = stats.norm.pdf(grille, 30, 6) * ((grille >= 15) & (grille <= 40))
    vrai_mix = float((poids * [p_dd(m, TAUX) for m in grille]).sum() / poids.sum())
    check(f"dd_distrib ≈ E[P(DD | m)], m ~ N(30, 6) tronquée : {vrai_mix:.3f} (à 3 pt)",
          abs(ligne["dd_distrib"] - vrai_mix) < 0.03)

    print("\n### 3. DD officiel (avec BLK)")
    _, tc, _ = RF.projeter(gl, "contreur", 30, s_n, sigma=6.0)
    print(f"  contreur : DD étroit {tc.loc[s_n, 'dd_saison']:.3f}, officiel "
          f"{tc.loc[s_n, 'dd_saison_off']:.3f}")
    check("DD officiel > DD étroit pour un contreur",
          tc.loc[s_n, "dd_saison_off"] > tc.loc[s_n, "dd_saison"] + 0.05)
    d = RF.drapeaux_dd(gl)
    check("DD officiel >= DD étroit sur toutes les lignes", bool((d["dd_off"] >= d["dd"]).all()))

    print("\n### 4. Ligne pondérée")
    n_n, n_p = tab.loc[s_n, "gp"], tab.loc[s_prec, "gp"]
    r_n, r_p = tab.loc[s_n, "dd_saison"], tab.loc[s_prec, "dd_saison"]
    dec = config.REFERENCE_DECAY
    attendu = (n_n * r_n + dec * n_p * r_p) / (n_n + dec * n_p)
    check(f"DD% pondéré = (N·r_N + {dec}·N−1·r_N−1) / (N + {dec}·N−1)",
          abs(tab.loc["PONDÉRÉ", "dd_saison"] - attendu) < 1e-12)

    print("\n### 5-6. Ambiguïté, extrapolation")
    try:
        RF.projeter(gl, "nikola", 30, s_n)
        check("« nikola » ambigu : refusé", False)
    except ValueError:
        check("« nikola » ambigu : refusé", True)
    _, _, al = RF.projeter(gl, "jokic", 46, s_n)
    check("46 min hors plage : alerte d'extrapolation", any("extrapolation" in a for a in al))
    check("rappel du rôle constant toujours présent", any("rôle constant" in a for a in alertes))

    print("\n### 7. Comparateur de soirée (slate)")
    soir = pd.Timestamp("2026-03-01")
    def avec_dates(df, debut, n_apres=0):
        df = df.copy()
        df["game_date"] = [debut + pd.Timedelta(days=k % 300) for k in range(len(df))]
        df["team_id"] = 100 + df["player_id"]
        return df
    h = pd.concat([avec_dates(joueur(rng, 11, "Juste Calibré", s_n, 900, TAUX), pd.Timestamp("2025-06-01")),
                   avec_dates(joueur(rng, 12, "Algo Gonflé", s_n, 900, TAUX), pd.Timestamp("2025-06-01")),
                   avec_dates(joueur(rng, 13, "Peu De Matchs", s_n, 6, TAUX), pd.Timestamp("2025-06-01"))],
                  ignore_index=True)
    vrai = vrai_mix                                      # E[P(DD|m)], m ~ N(30, 6) tronquée 15-40
    liste = pd.DataFrame({
        "player_id": [11, 12, 13, 14], "player_name": ["Juste Calibré", "Algo Gonflé",
                                                       "Peu De Matchs", "Rookie Inconnu"],
        "team_id": [111, 112, 113, 114], "archetype": ["big"] * 4,
        "minutes_prevues": [30.0] * 4, "sigma_minutes": [6.0] * 4,
        "p_dd": [vrai, vrai + 0.25, vrai + 0.25, 0.3], "p_joue": [1.0] * 4,
        "p_dd_joue": [np.nan] * 4, "cote_carte": [2.0] * 4})
    ordre = sorted(set(config.REFERENCE_SEASONS) | set(config.SEASONS))
    res = RF.comparer_soiree(liste, h, soir, s_n, ordre,
                             absents_par_equipe={111: {"Coéquipier Clé"}}).set_index("player_id")
    print(res[["p_algo", "p_ref", "n_eff", "ecart", "signal"]].round(3).to_string())
    check("algo calibré : pas de signal", not res.loc[11, "signal"])
    check("algo gonflé de 25 pt avec historique riche : signalé", res.loc[12, "signal"])
    check("6 matchs seulement : n_eff insuffisant, pas de signal", not res.loc[13, "signal"])
    check("sans historique : alerte", "aucun historique" in res.loc[14, "alertes"])
    # Historique sans aucun DD (5-12 min par match) : se sous l'hypothèse de
    # l'algo, pas celle de la référence (qui vaudrait 0 et signalerait tout).
    h0 = pd.concat([h, avec_dates(joueur(rng, 15, "Jamais Dd", s_n, 300, TAUX, 5, 12),
                                  pd.Timestamp("2025-06-01"))], ignore_index=True)
    l0 = pd.DataFrame({"player_id": [15, 15], "player_name": ["Jamais Dd"] * 2,
                       "team_id": [115, 115], "archetype": ["wing"] * 2,
                       "minutes_prevues": [9.0, 9.0], "sigma_minutes": [3.0, 3.0],
                       "p_dd": [0.01, 0.30], "p_joue": [1.0, 1.0], "cote_carte": [2.0, 2.0]})
    r0 = RF.comparer_soiree(l0, h0, soir, s_n, ordre)
    check("aucun DD dans l'historique, algo à 1 % : pas de signal", not r0.loc[0, "signal"])
    check("aucun DD dans l'historique, algo à 30 % : signalé", r0.loc[1, "signal"])
    check("rotation absente ce soir : alerte « la base peut sous-estimer »",
          "sous-estimer" in res.loc[11, "alertes"] and "Coéquipier Clé" in res.loc[11, "alertes"])
    check("repli p_dd / p_joue quand p_dd_joue manque", abs(res.loc[11, "p_algo"] - vrai) < 1e-12)
    faux = h.copy()
    fut = pd.to_datetime(faux["game_date"]) >= soir
    faux.loc[fut, ["pts", "reb", "ast"]] = 0
    res_f = RF.comparer_soiree(liste, faux, soir, s_n, ordre).set_index("player_id")
    check("aucune fuite : falsifier les matchs du soir et suivants ne change rien",
          float((res_f["p_ref"] - res["p_ref"]).abs().max(skipna=True)) == 0.0
          and bool(fut.any()))
    print("\n### 8. Tableau de lecture (page joueurs)")
    lignes = [  # (type, date, équipe, pts, reb, ast, stl, blk)
        ("PRE", "2026-10-05", "AAA", 10, 10, 10, 0, 0),   # TD
        ("PRE", "2026-10-08", "AAA", 2, 2, 2, 0, 0),
        ("RS", "2026-10-25", "AAA", 10, 2, 2, 0, 10),     # DD officiel (BLK)
        ("RS", "2026-11-02", "BBB", 12, 11, 1, 0, 0),     # DD, échangé ensuite
        ("RS", "2026-11-04", "BBB", 1, 1, 1, 0, 0)]
    t = pd.DataFrame([{"season": "2026-27", "season_type": ty, "game_id": f"g{k}",
                       "game_date": pd.Timestamp(dt), "player_id": 9, "player_name": "Neuf",
                       "team_abbr": eq, "minutes": 30.0, "pts": p, "reb": r, "ast": a,
                       "stl": st, "blk": b}
                      for k, (ty, dt, eq, p, r, a, st, b) in enumerate(lignes)])
    tj = RF.tableau_joueurs(t).set_index("bloc")
    check("présaison et saison régulière en deux blocs distincts",
          sorted(tj.index) == ["2026-27", "2026-27 PRE"])
    check("présaison : 2 matchs, 1 DD, 1 TD",
          tuple(tj.loc["2026-27 PRE", ["gp", "dd", "td"]]) == (2, 1, 1))
    check("saison régulière : 3 matchs, 2 DD officiels (dont un par les contres), 0 TD",
          tuple(tj.loc["2026-27", ["gp", "dd", "td"]]) == (3, 2, 0))
    check("équipe = la dernière du bloc", tj.loc["2026-27", "team_abbr"] == "BBB")
    check("moyennes du bloc RS exactes (pts, contres)", abs(tj.loc["2026-27", "pts"] - 23 / 3) < 1e-12
          and abs(tj.loc["2026-27", "blk"] - 10 / 3) < 1e-12)

    print("\n### 9. Repérage « À suivre »")
    cour = config.SEASONS[-1]
    i = ordre.index(cour)
    p1, p2, p3 = ordre[i - 1], ordre[i - 2], ordre[i - 3]
    debut = {p3: "2022-01-01", p2: "2023-01-01", p1: "2024-01-01",
             (cour, "PRE"): "2025-10-01", (cour, "RS"): "2025-11-01"}

    def serie(pid, saison, ty, n, mn, pts, reb, ast, stl=0, blk=0):
        base = pd.Timestamp(debut[(saison, ty)] if ty == "PRE" or saison == cour else debut[saison])
        return pd.DataFrame({"season": saison, "season_type": ty, "player_id": pid,
                             "player_name": f"J{pid}", "team_abbr": "AAA",
                             "game_id": [f"{saison}{ty}{pid}-{k}" for k in range(n)],
                             "game_date": [base + pd.Timedelta(hours=k) for k in range(n)],
                             "minutes": mn, "pts": pts, "reb": reb, "ast": ast, "stl": stl, "blk": blk})
    e = joueur(np.random.default_rng(5), 25, "J25", p1, 3000, TAUX, 10, 36)
    e = pd.concat([e, joueur(np.random.default_rng(6), 25, "J25", p2, 3000, TAUX, 10, 36)])
    e["season_type"], e["team_abbr"] = "RS", "AAA"
    e["game_date"] = [pd.Timestamp(debut[s]) + pd.Timedelta(hours=k)
                      for s, k in zip(e["season"], range(len(e)))]
    g9 = pd.concat([
        serie(21, p1, "RS", 40, 15.0, 4, 4, 1), serie(21, cour, "RS", 5, 30.0, 9, 9, 1),
        serie(21, cour, "PRE", 3, 40.0, 1, 1, 1),
        serie(22, p1, "RS", 20, 20.0, 5, 5, 1), serie(22, cour, "PRE", 3, 35.0, 5, 5, 1),
        serie(23, p3, "RS", 50, 35.0, 20, 12, 1), serie(23, p1, "RS", 30, 30.0, 5, 5, 1),
        serie(23, cour, "PRE", 1, 20.0, 1, 1, 1),
        serie(24, p1, "RS", 10, 20.0, 12, 12, 1),   # sous les deux seuils de minutes hautes
        e, serie(25, cour, "PRE", 1, 20.0, 1, 1, 1)], ignore_index=True)
    rp = lambda f, pre, forcer=(): RF.reperage(g9, cour, ordre, f, pre, forcer).set_index("player_id")
    a5, a10, ap = rp(5, False), rp(10, False), rp(5, True)
    check("hausse de minutes : 5 derniers à 30 contre 15, Δ = +15 exactement",
          (a5.loc[21, "min_rec"], a5.loc[21, "min_base"], a5.loc[21, "delta_min"], a5.loc[21, "n_base"]) == (30, 15, 15, 40))
    check("fenêtre 10 à cheval sur deux saisons : (5×30 + 5×15)/10 = 22,5, base 35 matchs",
          a10.loc[21, "min_rec"] == 22.5 and a10.loc[21, "n_base"] == 35)
    check("présaison antérieure aux matchs de saison : sans effet sur les 5 derniers",
          ap.loc[21, "min_rec"] == 30)
    check("présaison exclue par défaut : 5 derniers = saison passée, Δ = 0",
          a5.loc[22, "min_rec"] == 20 and a5.loc[22, "delta_min"] == 0)
    check("présaison incluse : (3×35 + 2×20)/5 = 29, base 18 matchs à 20, Δ = +9",
          (ap.loc[22, "min_rec"], ap.loc[22, "n_base"], ap.loc[22, "delta_min"]) == (29, 18, 9))
    check("saison hors période (N−3, tout en DD) ignorée : DD% = 0 sur 30 matchs",
          a5.loc[23, "dd_pct"] == 0 and a5.loc[23, "n_rs"] == 30
          and (a5.loc[23, "n_hautes"], a5.loc[23, "dd_hautes"]) == (30, 0))
    check("colonne vu : vrai pour un joueur de la saison, faux pour un forcé absent cette saison",
          bool(a5.loc[21, "vu"]) and not rp(5, False, {24}).loc[24, "vu"])
    check("pas vu cette saison : absent, sauf liste personnelle",
          24 not in a5.index and rp(5, False, {24}).loc[24, "dd_hautes"] == 0
          and rp(5, False, {24}).loc[24, "n_hautes"] == 0 and rp(5, False, {24}).loc[24, "dd_pct"] == 1)
    m_pot = config.REPERAGE_MINUTES_POTENTIEL
    vrai_p = p_dd(m_pot, TAUX)
    check(f"P(DD | {m_pot:g} min) par les taux ≈ vraie {vrai_p:.3f} (à 1 pt, 6 000 matchs)",
          abs(a5.loc[25, "p_pot"] - vrai_p) < 0.01)
    check("p_dd_taux = formule fermée (3 catégories, STL et BLK à zéro)",
          abs(RF.p_dd_taux([0.55, 0.36, 0.12, 0, 0], m_pot) - p_dd(m_pot, {**TAUX, "stl": 0})) < 1e-12)
    bas = joueur(np.random.default_rng(7), 26, "J26", p1, 3000, TAUX, 8, 20)
    bas["season_type"], bas["team_abbr"] = "RS", "AAA"
    bas["game_date"] = [pd.Timestamp(debut[p1]) + pd.Timedelta(hours=k) for k in range(len(bas))]
    a26 = RF.reperage(pd.concat([bas, serie(26, cour, "PRE", 1, 10.0, 1, 1, 1)]), cour, ordre, 5, False)
    check(f"extrapolation depuis 8-20 min seulement : ≈ vraie {vrai_p:.3f} (à 1,5 pt)",
          abs(a26.iloc[0]["p_pot"] - vrai_p) < 0.015)
    h25 = e[e["minutes"] >= config.REPERAGE_MINUTES_HAUTES]
    check("DD à minutes hautes = décompte direct",
          a5.loc[25, "dd_hautes"] == int(RF.drapeaux_dd(h25)["dd_off"].sum())
          and a5.loc[25, "n_hautes"] == len(h25))
    check("contexte : 2e stat des 5 derniers = 9 (9, 9, 1)", a5.loc[21, "s2_rec"] == 9)
    ligne = pd.DataFrame({"pts": [12], "reb": [3], "ast": [9], "stl": [1], "blk": [10]})
    check("2e meilleure stat officielle (contres compris) = 10", RF.deuxieme_stat(ligne).iloc[0] == 10)

    print("\n### 10. Rotation déclarée absente (alerte de l'onglet)")
    jour = pd.Timestamp("2025-12-01")
    pg = []
    for k in range(config.REALLOC_ROSTER_WINDOW):
        dt = jour - pd.Timedelta(days=config.REALLOC_ROSTER_WINDOW - k)
        for pid, tid, ab in ((101, 1, "AAA"), (102, 1, "AAA"), (103, 1, "AAA"), (201, 2, "BBB")):
            pg.append((cour, f"G{tid}-{k}", dt, pid, f"P{pid}", tid, ab, 30.0))
        if k == 0:
            pg.append((cour, f"G1-{k}", dt, 104, "P104", 1, "AAA", 5.0))
    prod = pd.DataFrame(pg, columns=["season", "game_id", "game_date", "player_id", "player_name",
                                     "team_id", "team_abbr", "minutes"])
    h = lambda x: jour + pd.Timedelta(hours=x)
    av = pd.DataFrame([(jour, h(10), 101, "OUT"), (jour, h(10), 102, "OUT"),
                       (jour, h(12), 102, "AVAILABLE"), (jour, h(10), 104, "OUT"),
                       (jour, h(10), 201, "QUESTIONABLE"), (jour - pd.Timedelta(days=1), h(-20), 103, "OUT")],
                      columns=["game_date", "captured_at", "player_id", "status"])
    abs_ = RF.absents_rotation(prod, av, jour, cour)
    print(f"  {abs_}")
    check("seul le titulaire encore OUT à la dernière version du jour est signalé",
          abs_ == {"AAA": ["P101"]})

    print("\n### 11. P(DD) vectorisée et minutes incertaines (cote seuil)")
    g = np.random.default_rng(3)
    tx = g.uniform(0, 0.8, (200, 5))
    mn = g.uniform(0, 45, (200, 3))
    ref_ = np.array([[RF.p_dd_taux(tx[i], mn[i, j]) for j in range(3)] for i in range(200)])
    check("p_dd_taux_grille = p_dd_taux (200 × 3 cas, à 1e-12)",
          float(np.abs(RF.p_dd_taux_grille(tx, mn) - ref_).max()) < 1e-12)
    m0 = mn[:, 0]
    check("minutes certaines (σ = 0) : valeur ponctuelle",
          float(np.abs(RF.p_dd_minutes_normales(tx, m0, 0.0) - ref_[:, 0]).max()) < 1e-12)
    xs = np.linspace(-8, 8, 8001)
    dens = stats.norm.pdf(xs)
    err = 0.0
    for sig in (3.0, 6.0, 10.0):
        num = np.array([(RF.p_dd_taux_grille(tx[i:i + 1], (m0[i] + sig * xs)[None, :])[0] * dens).sum()
                        / dens.sum() for i in range(60)])
        err = max(err, float(np.abs(RF.p_dd_minutes_normales(tx[:60], m0[:60], sig) - num).max()))
    check(f"E[P(DD | M)], M ~ N(m, σ ∈ {{3, 6, 10}}) = intégration fine (60 cas, erreur {err:.1e} < 1e-4)",
          err < 1e-4)

    print("\n### 12. Historique « la veille » (backtest de la cote seuil)")
    fins = g9.groupby("player_id")["game_date"].max()
    lendemain = pd.DataFrame([{"season": cour, "season_type": "RS", "player_id": pid, "player_name": f"J{pid}",
                               "team_abbr": "AAA", "game_id": f"demain-{pid}",
                               "game_date": fins[pid] + pd.Timedelta(days=1), "minutes": 1.0,
                               "pts": 99, "reb": 99, "ast": 99, "stl": 99, "blk": 99} for pid in (21, 25)])
    hv = RF.historique_avant(pd.concat([g9, lendemain], ignore_index=True), ordre, (5, 10))
    dem = hv[hv["game_id"].str.startswith("demain")].set_index("player_id")
    check("joueur 21 la veille : 45 matchs sur la période, 5 derniers à 150 min, 10 derniers à 225",
          (dem.loc[21, "n_per"], dem.loc[21, "min_w5"], dem.loc[21, "n_w10"], dem.loc[21, "min_w10"])
          == (45, 150, 10, 225))
    ident = [a5.loc[21, "min_rec"] == dem.loc[21, "min_w5"] / dem.loc[21, "n_w5"],
             a10.loc[21, "min_rec"] == dem.loc[21, "min_w10"] / dem.loc[21, "n_w10"],
             a5.loc[21, "min_base"] == (dem.loc[21, "min_per"] - dem.loc[21, "min_w5"])
             / (dem.loc[21, "n_per"] - dem.loc[21, "n_w5"]),
             abs(a5.loc[25, "dd_pct"] - dem.loc[25, "dd_per"] / dem.loc[25, "n_per"]) < 1e-12]
    taux25 = dem.loc[25, [f"{c}_per" for c in RF.CATS_OFF]].to_numpy(float) / dem.loc[25, "min_per"]
    ident.append(abs(a5.loc[25, "p_pot"] - RF.p_dd_taux(taux25, config.REPERAGE_MINUTES_POTENTIEL)) < 1e-12)
    check("mêmes définitions que reperage (minutes récentes, moyenne, DD %, potentiel)", all(ident))
    base = RF.historique_avant(g9, ordre, (1, 3, 10))
    t0 = pd.Timestamp(debut[p1]) + pd.Timedelta(hours=1500)
    faux = g9.copy()
    fut = faux["game_date"] >= t0
    faux.loc[fut, ["pts", "reb", "ast"]] = faux.loc[fut, ["pts", "reb", "ast"]] * 5 + 20
    faux.loc[fut, "minutes"] = 47.0
    hf = RF.historique_avant(faux, ordre, (1, 3, 10))
    cols = [c for c in base.columns if c not in ("y", "minutes") and not c.startswith("obs_")]
    passe = base["game_date"] <= t0
    ecart = (base.loc[passe, cols].reset_index(drop=True) != hf.loc[passe, cols].reset_index(drop=True)).to_numpy().sum()
    check(f"aucune fuite : falsifier le match du {t0:%d/%m %Hh} et la suite ne change rien jusqu'à lui inclus "
          f"({int(passe.sum())} lignes, {int(fut.sum())} matchs falsifiés)", ecart == 0 and fut.any())
    apres = (base.loc[~passe, cols].reset_index(drop=True) != hf.loc[~passe, cols].reset_index(drop=True)).to_numpy().sum()
    check("test non vide : les lignes postérieures, elles, changent", apres > 0)

    check("issues du match exposées à part (obs_*), égales aux stats du match",
          bool((hv.set_index("game_id").loc["demain-21", [f"obs_{c}" for c in RF.CATS_OFF]] == 99).all()))

    print("\n### 13. Recalibration isotonique (cote seuil)")
    G = RF.GRILLE_RECALIBRATION
    t4 = RF.table_isotonique(np.array([0.1, 0.2, 0.3, 0.4]), np.array([1, 0, 0, 1]))
    check("cas à la main : (1, 0, 0, 1) -> (1/3, 1/3, 1/3, 1), lu à 0,1 / 0,35 / 0,4",
          abs(t4[2] - 1 / 3) < 1e-12 and abs(t4[7] - 2 / 3) < 1e-12 and t4[8] == 1)
    gr = np.random.default_rng(8)
    pb = gr.uniform(0, 1, 200_000)
    vraie = lambda x: 0.05 + 0.8 * x
    tb = RF.table_isotonique(pb, (gr.uniform(size=len(pb)) < vraie(pb)).astype(float))
    interieur = (G >= 0.05) & (G <= 0.95)
    check(f"retrouve une calibration connue 0,05 + 0,8 p (écart max {np.abs(tb - vraie(G))[interieur].max():.3f} < 0,02)",
          np.abs(tb - vraie(G))[interieur].max() < 0.02)
    check("table croissante", bool(np.all(np.diff(tb) >= 0)))
    check("table identité : recalibrer ne change rien", np.allclose(RF.recalibrer(pb[:50], G), pb[:50]))

    print("\n### 13 bis. V4 : poids de la fenêtre estimés par régression")
    gv = np.random.default_rng(9)
    nv = 200_000
    mp = gv.uniform(10, 35, nv)
    mw = mp + gv.normal(0, 5, nv)
    mt = np.clip(3 + 0.4 * mw + 0.5 * mp + gv.normal(0, 6, nv), 1, None)
    tp = gv.uniform(0.05, 0.6, (nv, 5))
    tw = np.clip(tp + gv.normal(0, 0.1, (nv, 5)), 0, None)
    obs5 = gv.poisson(mt[:, None] * (0.25 * tw + 0.75 * tp))
    prm = RF.ajuster_seuil(mp, mw, tp, tw, mt, obs5)
    b0, b1, b2 = prm["minutes"]
    print(f"  minutes ~ {b0:.2f} + {b1:.3f}·fenêtre + {b2:.3f}·période, σ {prm['sigma']:.2f} ; "
          f"taux pts ({prm['taux'][0][0]:.3f}, {prm['taux'][0][1]:.3f})")
    check("poids des minutes retrouvés (0,4 fenêtre, 0,5 période, à 0,02)",
          abs(b1 - 0.4) < 0.02 and abs(b2 - 0.5) < 0.02)
    check("poids des taux retrouvés (0,25 fenêtre, 0,75 période, à 0,02, 5 catégories)",
          all(abs(a - 0.25) < 0.02 and abs(b - 0.75) < 0.02 for a, b in prm["taux"]))
    v2 = {"minutes": (0.0, 1.0, 0.0), "sigma": 6.0, "taux": ((0.0, 1.0),) * 5}
    check("V2 est le cas particulier (minutes de la fenêtre, taux de la période)",
          float(np.abs(RF.p_seuil_brute(v2, mp[:300], mw[:300], tp[:300], tw[:300])
                       - RF.p_dd_minutes_normales(tp[:300], mw[:300], 6.0)).max()) < 1e-12)

    print("\n### 14. Cote seuil dans la page = formule mesurée par le backtest")
    peu = pd.concat([serie(27, p1, "RS", 8, 25.0, 12, 12, 1), serie(27, cour, "PRE", 1, 20.0, 1, 1, 1)])
    g14 = pd.concat([g9, peu], ignore_index=True)
    v4 = {"minutes": (2.0, 0.45, 0.5), "sigma": 6.0, "taux": ((0.2, 0.8),) * 5, "table": G, "p_max": 1.01}
    s_id = {5: v4}
    r_id = RF.reperage(g14, cour, ordre, 5, True, seuil=s_id).set_index("player_id")
    cl = [f"{c}_per" for c in RF.CATS_OFF]
    taux_bt = dem.loc[25, cl].to_numpy(float)[None, :] / dem.loc[25, "min_per"]
    taux_w5 = dem.loc[25, [f"{c}_w5" for c in RF.CATS_OFF]].to_numpy(float)[None, :] / dem.loc[25, "min_w5"]
    p_bt = RF.p_seuil_brute(v4, [dem.loc[25, "min_per"] / dem.loc[25, "n_per"]], [dem.loc[25, "min_w5"] / 5],
                            taux_bt, taux_w5)[0]
    check(f"p_seuil (V4, table identité) = backtest la veille ({p_bt:.4f}), présaison incluse ou non",
          abs(r_id.loc[25, "p_seuil"] - p_bt) < 1e-12
          and abs(RF.reperage(g14, cour, ordre, 5, False, seuil=s_id).set_index("player_id").loc[25, "p_seuil"]
                  - p_bt) < 1e-12)
    r_nc = RF.reperage(g14, cour, ordre, 3, True, seuil=s_id).set_index("player_id")
    check("fenêtre sans paramètres mesurés : pas de cote, marquée non calibrée",
          r_nc["p_seuil"].isna().all() and not r_nc["seuil_calibre"].any() and r_id["seuil_calibre"].all())
    r_dem = RF.reperage(g14, cour, ordre, 5, True, seuil={5: {**v4, "table": 0.5 * G}}).set_index("player_id")
    check("table appliquée : table = ½ identité -> p_seuil divisé par 2",
          abs(r_dem.loc[25, "p_seuil"] - p_bt / 2) < 1e-12)
    check("moins de 10 matchs de saison régulière sur la période : pas de seuil", np.isnan(r_id.loc[27, "p_seuil"]))
    r_cap = RF.reperage(g14, cour, ordre, 5, True, seuil={5: {**v4, "p_max": p_bt - 1e-9}}).set_index("player_id")
    check("P brute au-delà de la zone mesurée : pas de seuil, marqué hors zone",
          np.isnan(r_cap.loc[25, "p_seuil"]) and bool(r_cap.loc[25, "seuil_hors_zone"])
          and not bool(r_id.loc[25, "seuil_hors_zone"]))
    sans = RF.reperage(g14, cour, ordre, 3, True).set_index("player_id")
    parti = pd.concat([serie(28, p1, "RS", 20, 25.0, 12, 12, 1).assign(team_abbr="BBB"),
                       serie(28, cour, "PRE", 1, 20.0, 1, 1, 1).assign(team_abbr="CCC")])
    r_tr = RF.reperage(pd.concat([g14, parti], ignore_index=True), cour, ordre, 5, True,
                       seuil=s_id).set_index("player_id")
    check("changement d'équipe dans la fenêtre : pas de seuil, marqué transfert",
          np.isnan(r_tr.loc[28, "p_seuil"]) and bool(r_tr.loc[28, "seuil_transfert"])
          and not bool(r_tr.loc[25, "seuil_transfert"]))
    check("fenêtre de la saison passée signalée (joueur 25), pas celle de la saison en cours (joueur 21)",
          bool(r_tr.loc[25, "seuil_fen_passee"]) and not bool(r_tr.loc[21, "seuil_fen_passee"]))
    check("profil sans cote seuil pour cette fenêtre : pas de seuil" if 3 not in (config.REPERAGE_SEUIL or {})
          else "profil avec cote seuil pour cette fenêtre : seuil calculé",
          sans["p_seuil"].isna().all() if 3 not in (config.REPERAGE_SEUIL or {})
          else sans.loc[25, "p_seuil"] > 0)
    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
