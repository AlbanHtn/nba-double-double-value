"""Cote seuil de l'onglet « À suivre » : quelle P(DD | joue) est calibrée ?

    DDVALUE_LEAGUE=nba python scripts/run_reperage_seuil_eval.py
    DDVALUE_LEAGUE=nba python scripts/run_reperage_seuil_eval.py --params   (paramètres seuls)

Pour chaque match de saison régulière de test, la P(DD) est calculée avec ce
que la page aurait vu la veille (`reference.historique_avant`, test de fuite
§12), puis comparée au DD officiel réalisé. Quatre méthodes, fenêtres N :
- V0 : taux par minute ET minutes de la période (aucune récence) ;
- V1 : taux de la période, minutes des N derniers matchs, valeur ponctuelle ;
- V2 : taux de la période, minutes ~ N(minutes des N derniers, σ_N) ;
- V3 : taux ET minutes des N derniers matchs (forme pure), même σ_N.
σ_N (et σ_0 pour V0) = écart-type des minutes réalisées autour de la
prévision, estimé sur les seules saisons ANTÉRIEURES à la saison de test.
Période = saison du match et les REPERAGE_SAISONS_PRECEDENTES précédentes.
Éligibles : >= 10 matchs sur la période et N matchs dans la fenêtre.

CRITÈRE FIXÉ AVANT LANCEMENT (19/10/2026) : pour chaque N, la méthode retenue
est celle de plus faible perte logarithmique parmi celles dont |biais| <= 1 pt
sur l'ensemble ET sur les deux sous-groupes « minutes en hausse »
(fenêtre >= moyenne de période + 5 min) et « outsiders » (moyenne < 22 min et
DD% de période <= 25 %). ECE comparée à sa référence nulle
(`calibration_test`), biais avec IC 95 % par bootstrap de grappes
joueur-saison. Si aucune méthode ne passe : pas de cote seuil pour ce N.

AJOUT APRÈS LECTURE DES RÉSULTATS (19/10/2026, déclaré comme tel) : V2 passait
le critère pour N = 5 et 10, mais surestimait de +1 à +3 pt dans la zone
P = 20-80 %, celle des paris. Une recalibration de Platt (a + b·logit p) a
été écartée (elle sous-estime de −2 à −5,6 pt au-dessus de 40 %). La méthode
« V2 + isotonique » applique `reference.table_isotonique`, ajustée sur les
seules saisons ANTÉRIEURES à la saison de test, puis `recalibrer`. Le tableau
par tranche de P donne la zone des paris ; la table finale (toutes saisons)
était celle de production le 19/10, remplacée le 20/10 par V4 (ci-dessous).
V4 (option demandée par l'auteur le 20/10/2026, pour une cote qui suive la
fenêtre choisie) : minutes prévues = b0 + b1·minutes de la fenêtre + b2·minutes
de la période, taux = c1·taux de la fenêtre + c2·taux de la période par
catégorie, coefficients par moindres carrés (`reference.ajuster_seuil`) sur
les saisons antérieures, puis recalibration isotonique (même entraînement,
sous-échantillon de 60 000 matchs). Même critère, fixé avant lancement :
retenue pour un N si |biais| <= 1 pt sur les trois groupes ; entre V2 +
isotonique et V4, perte log minimale. Paramètres de production (toutes
saisons) : `reports/<ligue>/reperage_seuil_params.json`, recopiés dans
`leagues/<ligue>.py` (REPERAGE_SEUIL).
Table de production ajustée sur TOUS les matchs éligibles (20/10/2026) : un
sous-échantillon de 150 000 la déplaçait de 1 à 2 pt en moyenne entre 20 et
80 % d'un tirage à l'autre. `--params` ne recalcule que ces paramètres (même
code, déterministe) et garde la méthode retenue du dernier fichier écrit.
Sous-groupes ajoutés ensuite, pour la fenêtre de production
(5 matchs le 19/10, puis chaque N pour V4) : 5 premiers matchs et premier match de la saison
(fenêtre sur la saison passée), changement d'équipe dans la fenêtre.
Sortie : `reports/<ligue>/reperage_seuil_eval_report.txt`.
"""

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.analysis import calibration as CAL
from ddvalue.analysis import reference as RF

FENETRES = (1, 2, 3, 5, 10)
MIN_PER = 10
HAUSSE, OUT_MIN, OUT_DD = 5.0, 22.0, 0.25
BIAIS_MAX = 0.01
PREMIERE_SAISON_TEST = 2   # indice dans l'ordre : deux saisons d'entraînement pour σ
TRANCHES = [0, .05, .1, .2, .3, .4, .5, .6, .7, .8, 1.0001]


def prob(taux, m, sigma, bloc=40000):
    out = np.empty(len(m))
    for i in range(0, len(m), bloc):
        out[i:i + bloc] = RF.p_dd_minutes_normales(taux[i:i + bloc], m[i:i + bloc],
                                                   sigma[i:i + bloc] if np.ndim(sigma) else sigma)
    return out


def mesures(p, y, grappes, rng):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    codes, inv = np.unique(grappes, return_inverse=True)
    s_err = np.bincount(inv, weights=p - y)
    s_n = np.bincount(inv)
    tirs = rng.integers(0, len(codes), (400, len(codes)))
    bs = s_err[tirs].sum(axis=1) / s_n[tirs].sum(axis=1)
    cal = CAL.calibration_test(p, y, n_sims=200)
    return {"n": len(p), "p": p.mean(), "y": y.mean(), "biais": (p - y).mean(),
            "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
            "ece": cal.ece, "ece0": cal.ece_null_mean, "pv": cal.p_value,
            "logloss": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
            "brier": np.mean((p - y) ** 2)}


def params_production(m_per, m_w, taux_per, tw, reel, obs, y, ok) -> dict:
    """Paramètres V4 de production pour une fenêtre : régressions et table
    isotonique sur TOUS les matchs éligibles (déterministe)."""
    prm = RF.ajuster_seuil(m_per[ok], m_w[ok], taux_per[ok], tw[ok], reel[ok], obs[ok])
    prm["table"] = tuple(round(float(v), 4) for v in RF.table_isotonique(
        RF.p_seuil_brute(prm, m_per[ok], m_w[ok], taux_per[ok], tw[ok]), y[ok]))
    return prm


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    con = duckdb.connect(str(config.REFERENCE_DB_PATH), read_only=True)
    gl = con.execute("SELECT season, season_type, game_id, game_date, player_id, team_abbr, minutes, "
                     "pts, reb, ast, stl, blk FROM player_game WHERE season_type = 'RS'").df()
    con.close()
    ordre = sorted(gl["season"].unique())
    h = RF.historique_avant(gl, ordre, FENETRES)
    h["rang"] = h["season"].map({s: i for i, s in enumerate(ordre)})
    h["grappe"] = h["season"] + "-" + h["player_id"].astype(str)
    eq = gl.drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"])["team_abbr"]
    h["eq"] = eq.reindex(pd.MultiIndex.from_arrays([h["game_id"], h["player_id"]])).to_numpy()
    tri = h.sort_values(["player_id", "game_date", "game_id"])
    h["k_saison"] = tri.groupby(["player_id", "season"]).cumcount().reindex(h.index)
    F = 5   # fenêtre de l'analyse V2 du 19/10 (sous-groupes V2 + isotonique)
    precedentes = [tri.groupby("player_id")["eq"].shift(i) for i in range(1, F + 1)]
    h["transfert"] = pd.Series(np.any([(q.notna() & (q != tri["eq"])).to_numpy() for q in precedentes], axis=0),
                               index=tri.index).reindex(h.index)
    sous_groupes = None
    cats = RF.CATS_OFF
    rng = np.random.default_rng(0)
    test_saisons = ordre[PREMIERE_SAISON_TEST:]

    def sigma_par_saison(res, ok):
        """σ estimé sur les saisons strictement antérieures, pour chaque ligne."""
        sig = np.full(len(h), np.nan)
        for s in test_saisons:
            r = h["rang"].to_numpy()
            train = ok & (r < ordre.index(s))
            sig[(h["season"] == s).to_numpy()] = np.std(res[train])
        return sig

    base_ok = (h["n_per"] >= MIN_PER).to_numpy()
    m_per = (h["min_per"] / h["n_per"].where(h["n_per"] > 0)).to_numpy()
    taux_per = h[[f"{c}_per" for c in cats]].to_numpy(float) / h["min_per"].to_numpy()[:, None]
    dd_per = (h["dd_per"] / h["n_per"].where(h["n_per"] > 0)).to_numpy()
    y = h["y"].to_numpy(float)
    reel = h["minutes"].to_numpy(float)
    sig0 = sigma_par_saison(reel - m_per, base_ok)
    est_test = h["season"].isin(test_saisons).to_numpy()
    obs = h[[f"obs_{c}" for c in cats]].to_numpy(float)
    if "--params" in sys.argv:
        fj = config.REPORTS_DIR / "reperage_seuil_params.json"
        ancien = json.loads(fj.read_text(encoding="utf-8"))
        sortie = {}
        for n in FENETRES:
            ok = base_ok & (h[f"n_w{n}"] == n).to_numpy()
            m_w = (h[f"min_w{n}"] / n).to_numpy()
            tw = np.nan_to_num(h[[f"{c}_w{n}" for c in cats]].to_numpy(float)
                               / np.where(h[f"min_w{n}"] > 0, h[f"min_w{n}"], np.nan)[:, None])
            sortie[str(n)] = {**params_production(m_per, m_w, taux_per, tw, reel, obs, y, ok),
                              "retenu": ancien[str(n)]["retenu"]}
        fj.write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"-> {fj}")
        return

    L = [f"COTE SEUIL « À SUIVRE » — calibration de P(DD | joue), {config.LEAGUE}",
         f"Saisons de test {test_saisons[0]} à {test_saisons[-1]} ; σ estimé sur les saisons antérieures.",
         f"Critère fixé avant lancement : |biais| <= {100 * BIAIS_MAX:g} pt sur l'ensemble, les « minutes en hausse »"
         f" (>= +{HAUSSE:g} min) et les outsiders (< {OUT_MIN:g} min, DD% <= {100 * OUT_DD:g} %), puis perte log minimale.", ""]
    choix, params_prod, sous_v4 = {}, {}, {}
    for n in FENETRES:
        ok = base_ok & (h[f"n_w{n}"] == n).to_numpy()
        m_w = (h[f"min_w{n}"] / n).to_numpy()
        sigN = sigma_par_saison(reel - m_w, ok)
        sel = ok & est_test
        taux_w = h[[f"{c}_w{n}" for c in cats]].to_numpy(float) / np.where(h[f"min_w{n}"] > 0, h[f"min_w{n}"], np.nan)[:, None]
        preds = {
            "V0 période": prob(taux_per[sel], m_per[sel], sig0[sel]),
            "V1 fenêtre, ponctuel": prob(taux_per[sel], m_w[sel], 0.0),
            "V2 fenêtre, σ_N": prob(taux_per[sel], m_w[sel], sigN[sel]),
            "V3 forme pure": prob(np.nan_to_num(taux_w[sel]), m_w[sel], sigN[sel]),
        }
        # V2 + isotonique : table ajustée sur les saisons antérieures (V2 calculé
        # aussi sur l'entraînement, avec le σ propre à chaque saison).
        p_tout = np.full(len(h), np.nan)
        sig_tout = sigma_par_saison(reel - m_w, ok)
        sig_tout[(h["season"] == ordre[1]).to_numpy()] = np.std((reel - m_w)[ok & (h["rang"] == 0).to_numpy()])
        en = ok & ~np.isnan(sig_tout)
        p_tout[en] = prob(taux_per[en], m_w[en], sig_tout[en])
        iso = np.full(sel.sum(), np.nan)
        rang_sel = h.loc[sel, "rang"].to_numpy()
        for s in test_saisons:
            tr = en & (h["rang"] < ordre.index(s)).to_numpy()
            ici = rang_sel == ordre.index(s)
            iso[ici] = RF.recalibrer(preds["V2 fenêtre, σ_N"][ici], RF.table_isotonique(p_tout[tr], y[tr]))
        preds["V2 + isotonique"] = iso
        # V4 : poids estimés sur les saisons antérieures, puis isotonique.
        tw = np.nan_to_num(taux_w)
        v4 = np.full(sel.sum(), np.nan)
        for s_ in test_saisons:
            tr = ok & (h["rang"] < ordre.index(s_)).to_numpy()
            prm = RF.ajuster_seuil(m_per[tr], m_w[tr], taux_per[tr], tw[tr], reel[tr], obs[tr])
            ici = rang_sel == ordre.index(s_)
            idx_sel = np.flatnonzero(sel)[ici]
            brute = RF.p_seuil_brute(prm, m_per[idx_sel], m_w[idx_sel], taux_per[idx_sel], tw[idx_sel])
            ech = rng.choice(np.flatnonzero(tr), size=min(60000, tr.sum()), replace=False)
            table = RF.table_isotonique(RF.p_seuil_brute(prm, m_per[ech], m_w[ech], taux_per[ech], tw[ech]), y[ech])
            v4[ici] = RF.recalibrer(brute, table)
            if s_ == test_saisons[-1]:
                note_v4 = (f"  V4, poids estimés avant {s_} : minutes {tuple(round(v, 3) for v in prm['minutes'])}, "
                         f"σ {prm['sigma']:.2f}, taux (fenêtre, période) "
                           + ", ".join(f"{c}: ({a:.2f}, {b:.2f})" for c, (a, b) in zip(cats, prm["taux"])))
        preds["V4 poids + isotonique"] = v4
        params_prod[n] = params_production(m_per, m_w, taux_per, tw, reel, obs, y, ok)
        if n == F:
            sous_groupes = (sel, iso)
        sous_v4[n] = (sel, v4)
        groupes = {"ensemble": np.ones(sel.sum(), bool),
                   "minutes en hausse": (m_w[sel] - m_per[sel]) >= HAUSSE,
                   "outsiders": (m_per[sel] < OUT_MIN) & (dd_per[sel] <= OUT_DD)}
        sig_txt = ", ".join(f"{s}: {v:.2f}" for s, v in
                            pd.Series(sigN[sel]).groupby(h.loc[sel, "season"].to_numpy()).first().items())
        L += [f"=== N = {n} derniers matchs — {sel.sum()} matchs de test ; σ_N par saison : {sig_txt}",
              note_v4,
              f"  {'méthode':<22}{'groupe':<19}{'n':>8}{'P moy':>8}{'DD obs':>8}{'biais':>8}{'IC 95 %':>17}"
              f"{'ECE':>7}{'réf.':>7}{'p':>7}{'logloss':>9}"]
        valides = {}
        for nom, p in preds.items():
            res = {}
            for gnom, gm in groupes.items():
                r = mesures(p[gm], y[sel][gm], h.loc[sel, "grappe"].to_numpy()[gm], rng)
                res[gnom] = r
                L.append(f"  {nom:<22}{gnom:<19}{r['n']:8d}{100 * r['p']:8.2f}{100 * r['y']:8.2f}"
                         f"{100 * r['biais']:+8.2f}  [{100 * r['lo']:+5.2f} ; {100 * r['hi']:+5.2f}]"
                         f"{r['ece']:7.2f}{r['ece0']:7.2f}{r['pv']:7.3f}{r['logloss']:9.4f}")
            if all(abs(res[g]["biais"]) <= BIAIS_MAX for g in groupes):
                valides[nom] = res["ensemble"]["logloss"]
        retenu = min(valides, key=valides.get) if valides else None
        choix[n] = retenu
        L.append(f"  -> retenu pour N = {n} : {retenu or 'AUCUNE méthode ne passe le critère'}")
        if retenu:
            p = preds[retenu]
            q = pd.qcut(p, 10, duplicates="drop")
            t = pd.DataFrame({"q": q, "p": p, "y": y[sel]}).groupby("q", observed=True).agg(
                n=("y", "size"), predit=("p", "mean"), observe=("y", "mean"))
            L += ["  calibration par décile (méthode retenue) :"]
            L += ["    " + ligne for ligne in (t.assign(predit=100 * t.predit, observe=100 * t.observe)
                                              .round(2).to_string(index=False).splitlines())]
            L.append(f"  σ_N à utiliser en production (toutes saisons disponibles) : "
                     f"{np.std((reel - m_w)[ok]):.3f}")
        L.append("  zone des paris, par tranche de P (écart prédit − observé, IC 95 % par grappes) :")
        for nom in ("V2 fenêtre, σ_N", "V2 + isotonique", "V4 poids + isotonique"):
            p = preds[nom]
            yy, gg = y[sel], h.loc[sel, "grappe"].to_numpy()
            z = (p >= 0.2) & (p < 0.8)
            L.append(f"    {nom} : zone 20-80 % {100 * (p[z] - yy[z]).mean():+.2f} pt (n = {z.sum()})")
            for iv, idx in pd.Series(np.arange(len(p))).groupby(pd.cut(p, TRANCHES, right=False), observed=True):
                ii = idx.to_numpy()
                if len(ii) < 200:
                    continue
                codes, inv = np.unique(gg[ii], return_inverse=True)
                se, sn = np.bincount(inv, weights=p[ii] - yy[ii]), np.bincount(inv)
                t = rng.integers(0, len(codes), (300, len(codes)))
                bs = se[t].sum(axis=1) / sn[t].sum(axis=1)
                L.append(f"      P {str(iv):<14} n={len(ii):7d}  prédit {100 * p[ii].mean():5.1f}  observé "
                         f"{100 * yy[ii].mean():5.1f}  écart {100 * (p[ii] - yy[ii]).mean():+5.2f} "
                         f"[{100 * np.percentile(bs, 2.5):+5.2f} ; {100 * np.percentile(bs, 97.5):+5.2f}]")
        p_prod = prob(taux_per[ok], m_w[ok], np.std((reel - m_w)[ok]))
        L.append("  table isotonique de production (toutes saisons, σ_N toutes saisons) : ("
                 + ", ".join(f"{v:.4f}" for v in RF.table_isotonique(p_prod, y[ok])) + ")")
        L.append("")
    for n, (sel, v4) in sous_v4.items():
        yy, gg = y[sel], h.loc[sel, "grappe"].to_numpy()
        L.append(f"=== Sous-groupes, V4 poids + isotonique, N = {n}")
        for nom, gm in (("1er match de la saison", (h.loc[sel, "k_saison"] == 0).to_numpy()),
                        ("changement d'équipe dans la fenêtre", h.loc[sel, "transfert"].to_numpy(bool))):
            ii = gm & (v4 >= 0.2) & (v4 < 0.8)
            codes, inv = np.unique(gg[ii], return_inverse=True)
            se, sn = np.bincount(inv, weights=v4[ii] - yy[ii]), np.bincount(inv)
            t = rng.integers(0, len(codes), (400, len(codes)))
            bs = se[t].sum(axis=1) / sn[t].sum(axis=1)
            L.append(f"  {nom:<38}P 20-80 %  n={ii.sum():7d}  écart {100 * (v4[ii] - yy[ii]).mean():+5.2f} "
                     f"[{100 * np.percentile(bs, 2.5):+5.2f} ; {100 * np.percentile(bs, 97.5):+5.2f}]")
    if sous_groupes is not None:
        sel, iso = sous_groupes
        yy, gg = y[sel], h.loc[sel, "grappe"].to_numpy()
        L.append(f"=== Sous-groupes, V2 + isotonique, N = {F}")
        for nom, gm in (("5 premiers matchs de la saison", (h.loc[sel, "k_saison"] < 5).to_numpy()),
                        ("1er match de la saison", (h.loc[sel, "k_saison"] == 0).to_numpy()),
                        ("changement d'équipe dans la fenêtre", h.loc[sel, "transfert"].to_numpy(bool))):
            for zone, zz in (("toutes P", np.ones(len(iso), bool)), ("P 20-80 %", (iso >= 0.2) & (iso < 0.8))):
                ii = gm & zz
                codes, inv = np.unique(gg[ii], return_inverse=True)
                se, sn = np.bincount(inv, weights=iso[ii] - yy[ii]), np.bincount(inv)
                t = rng.integers(0, len(codes), (400, len(codes)))
                bs = se[t].sum(axis=1) / sn[t].sum(axis=1)
                L.append(f"  {nom:<38}{zone:<11}n={ii.sum():7d}  prédit {100 * iso[ii].mean():5.2f}  observé "
                         f"{100 * yy[ii].mean():5.2f}  écart {100 * (iso[ii] - yy[ii]).mean():+5.2f} "
                         f"[{100 * np.percentile(bs, 2.5):+5.2f} ; {100 * np.percentile(bs, 97.5):+5.2f}]")
        L.append("")
    L.append("Résumé : " + " ; ".join(f"N={n} -> {choix[n] or 'aucune'}" for n in FENETRES))
    sortie = {str(n): {**params_prod[n], "retenu": choix[n]} for n in FENETRES}
    fj = config.REPORTS_DIR / "reperage_seuil_params.json"
    fj.write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    L.append(f"Paramètres V4 de production : {fj.name}")
    txt = "\n".join(L)
    print(txt)
    out = config.REPORTS_DIR / "reperage_seuil_eval_report.txt"
    out.write_text(txt + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
