"""Bilan du protocole et analyse de ce qui marche (DECISIONS 2026-10-24).

    DDVALUE_LEAGUE=nba python scripts/run_analyse_protocole.py

À relancer après chaque soirée soldée (après le passage de la tâche Matin).
Lecture seule. Sortie : `reports/<ligue>/bilan_analyse.txt` (gitignoré : dérivé
des cotes).

OBJECTIF (demande de l'auteur, 24/10/2026) : ne PAS influencer l'algo, qui suit ses
règles gelées, mais chercher quelles lectures aident à décider ensuite. Chaque
constat porte son effectif ; en dessous de 30 observations, aucune conclusion :
on décrit. Toute comparaison de calibration passe par `calibration_test`
(référence sous hypothèse nulle, jamais zéro), tout biais par un IC bootstrap de
grappes joueur (stats-pieges.md).
"""

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.analysis import bilan as B
from ddvalue.analysis import calibration as C
from ddvalue.ingest.availability import normaliser_nom

MIN_N = 30
rng = np.random.default_rng(0)


def ic_biais(p, y, grappes, n_boot=2000):
    p, y = np.asarray(p, float), np.asarray(y, float)
    ids, inv = np.unique(np.asarray(grappes), return_inverse=True)
    sr, sn = np.bincount(inv, weights=p - y), np.bincount(inv).astype(float)
    t = rng.integers(0, len(ids), (n_boot, len(ids)))
    b = sr[t].sum(1) / sn[t].sum(1)
    return float((p - y).mean()), *np.percentile(b, [2.5, 97.5])


def fmt_biais(p, y, g):
    m, lo, hi = ic_biais(p, y, g)
    return f"biais {100 * m:+.1f} pt [{100 * lo:+.1f} ; {100 * hi:+.1f}]"


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    con = db.connect(read_only=True)
    slate = con.execute("SELECT * FROM slate_prediction WHERE bilan_at IS NOT NULL ORDER BY slate_date").df()
    con.close()
    dates = sorted(pd.to_datetime(slate["slate_date"]).dt.normalize().unique())
    cotes = {d: B.lire_cotes(config.COTES_DIR, d) for d in dates}
    P = B.paris_protocole(slate, cotes)
    L = [f"BILAN DU PROTOCOLE ET ANALYSE — {config.LEAGUE.upper()} — soirées soldées : "
         + ", ".join(f"{d:%d/%m}" for d in dates), "=" * 100, ""]

    # ------------------------------------------------------------------ 1. bilan
    L += ["1. PARIS DU PROTOCOLE (segment gelé, meilleure cote Winamax / Unibet / Betclic >= cote mini, 1 unité fixe)", ""]
    L.append(f"  {'soirée':<8}{'paris':>6}{'DD':>4}{'att.':>6}{'P&L':>8}{'ROI':>8}{'cumul':>8}   {'Kelly 1/8 (hypoth.)':>22}")
    cum = 0.0
    for d in dates:
        s = P[(P["date"] == d) & P["pari"]]
        r = B.resume(s)
        cum += r["pnl"]
        L.append(f"  {d:%d/%m}   {r['n']:>6}{r['gagnes']:>4}{r['attendus']:>6.1f}{r['pnl']:>+8.2f}"
                 f"{(100 * r['roi'] if r['n'] else float('nan')):>+7.0f}%{cum:>+8.2f}   "
                 f"{r['pnl_kelly']:>+8.2f} u sur {r['mise_kelly']:.1f} u misées")
    paris = P[P["pari"]].copy()
    R = B.resume(paris)
    L += ["", f"  TOTAL : {R['n']} paris soldés ({R['void']} remboursés), {R['gagnes']} DD (attendus {R['attendus']:.1f}), "
          f"P&L {R['pnl']:+.2f} u, ROI {100 * R['roi']:+.0f} %.",
          f"  Mise fixe de 1 u ; Kelly 1/8 plafonné à {B.KELLY_PLAFOND:g} u (hypothétique) : P&L {R['pnl_kelly']:+.2f} u "
          f"sur {R['mise_kelly']:.1f} u misées, ROI {100 * R['roi_kelly']:+.0f} %."]
    s = paris[paris["issue"].isin(["WIN", "LOSE"])]
    if len(s):
        gains = s[s["pnl"] > 0].sort_values("pnl", ascending=False)
        top = gains.iloc[0] if len(gains) else None
        L.append(f"  Concentration : "
                 + (f"le plus gros gain ({top['joueur']}, {top['date']:%d/%m}, cote {top['cote']:g}, {top['pnl']:+.1f} u) "
                    f"fait {100 * top['pnl'] / R['pnl']:.0f} % du P&L total." if top is not None and R['pnl'] != 0 else "aucun gain."))
        # variantes de robustesse
        L += ["", "  Sensibilité (mêmes paris, autres conventions) :"]
        for nom, m in (("Winamax seulement (remboursement confirmé)", s["book"] == "winamax"),
                       ("hors cotes >= 15 (prix par défaut possibles)", s["cote"] < 15),
                       ("cotes < 5 (favoris)", s["cote"] < 5), ("cotes >= 5", s["cote"] >= 5)):
            r = B.resume(s[m])
            L.append(f"    {nom:<46} n = {r['n']:>3}, DD {r['gagnes']:>2} (att. {r['attendus']:.1f}), P&L {r['pnl']:+.2f} u, "
                     f"ROI {100 * r['roi'] if r['n'] else float('nan'):+.0f} %")
    L += ["", "  Écart à l'espérance : sous l'hypothèse que P est juste, le nombre de DD suit une loi de Poisson-binomiale ;",
          f"  l'écart-type vaut {np.sqrt((s['p'] * (1 - s['p'])).sum()) if len(s) else float('nan'):.2f} DD, "
          f"l'écart observé {R['gagnes'] - R['attendus']:+.1f} DD."]

    # ----------------------------------------------- 1 bis. value hors segment (info)
    hs = P[(~P["seg"]) & P["value"] & P["issue"].isin(["WIN", "LOSE"])]
    L += ["", "1 bis. VALUE HORS SEGMENT (information, hors protocole : modèle non validé sur ces profils)"]
    r = B.resume(hs)
    L.append(f"  {r['n']} cas, {r['gagnes']} DD (attendus {r['attendus']:.1f}), P&L {r['pnl']:+.2f} u à 1 u fixe, "
             f"ROI {100 * r['roi'] if r['n'] else float('nan'):+.0f} %.")
    for a in sorted(hs["archetype"].unique()):
        r = B.resume(hs[hs["archetype"] == a])
        L.append(f"    {a:<10} n = {r['n']:>3}, DD {r['gagnes']:>2} (att. {r['attendus']:.1f}), P&L {r['pnl']:+.2f} u")

    # ------------------------------------------------------- 2. calibration
    jou = slate[(slate["minutes_reel"] > 0) & slate["dd_reel"].notna()].copy()
    jou["y"] = jou["dd_reel"].astype(float)
    jou["seg"] = ((jou["archetype"] == config.SEGMENT_ARCHETYPE)
                  & jou["minutes_prevues"].between(config.SEGMENT_MIN_MINUTES, config.SEGMENT_MAX_MINUTES))
    L += ["", "2. CALIBRATION DE P(DD | joue) — tous les joueurs listés qui ont joué (pas seulement les paris)", ""]
    for nom, m in (("tous", jou["p_dd_joue"] >= 0), ("segment gelé", jou["seg"]), ("hors segment", ~jou["seg"])):
        d = jou[m]
        if len(d) < MIN_N:
            L.append(f"  {nom:<14} n = {len(d)} : trop peu."); continue
        t = C.calibration_test(d["p_dd_joue"].to_numpy(), d["y"].to_numpy())
        L.append(f"  {nom:<14} n = {len(d):>4}, P moy {100 * d['p_dd_joue'].mean():5.2f} %, DD obs {100 * d['y'].mean():5.2f} %, "
                 f"{fmt_biais(d['p_dd_joue'], d['y'], d['player_id'])}, ECE {t.ece:.2f} (réf. nulle {t.ece_null_mean:.2f}, p = {t.p_value:.3f})")
    L += ["", "  Par tranche de P (tous les joueurs) :", f"  {'tranche':<12}{'n':>5}{'P moy':>8}{'DD obs':>8}{'écart':>8}"]
    for lo, hi in ((0, .02), (.02, .05), (.05, .1), (.1, .2), (.2, .4), (.4, .6), (.6, 1.01)):
        d = jou[(jou["p_dd_joue"] >= lo) & (jou["p_dd_joue"] < hi)]
        if len(d):
            L.append(f"  [{100 * lo:>3.0f}-{min(100, 100 * hi):>3.0f}[ {len(d):>5}{100 * d['p_dd_joue'].mean():>8.1f}"
                     f"{100 * d['y'].mean():>8.1f}{100 * (d['p_dd_joue'].mean() - d['y'].mean()):>+8.1f}"
                     + ("   (n < 30 : description)" if len(d) < MIN_N else ""))

    # ------------------------------------------------------- 3. minutes
    L += ["", "3. MINUTES : prévues contre réelles (joueurs qui ont joué)", ""]
    jou["err_min"] = jou["minutes_reel"] - jou["minutes_prevues"]
    for nom, m in (("tous", jou["err_min"].notna()), ("segment gelé", jou["seg"]), ("hors segment", ~jou["seg"])):
        d = jou[m]
        L.append(f"  {nom:<14} n = {len(d):>4}, erreur moyenne {d['err_min'].mean():+.1f} min, écart-type {d['err_min'].std():.1f}, "
                 f"MAE {d['err_min'].abs().mean():.1f}")
    for a in sorted(jou["archetype"].unique()):
        d = jou[jou["archetype"] == a]
        if len(d) >= MIN_N:
            L.append(f"    {a:<10} n = {len(d):>4}, erreur moyenne {d['err_min'].mean():+.1f} min")
    # DD obtenu selon que le joueur a joué plus ou moins que prévu (segment)
    d = jou[jou["seg"]]
    if len(d) >= MIN_N:
        L += ["", f"  Segment gelé (n = {len(d)}) — DD réalisé selon l'écart de minutes :"]
        for nom, m in (("a joué >= 3 min de moins que prévu", d["err_min"] <= -3), ("à ±3 min", d["err_min"].abs() < 3),
                       ("a joué >= 3 min de plus que prévu", d["err_min"] >= 3)):
            x = d[m]
            L.append(f"    {nom:<38} n = {len(x):>3}, P moy {100 * x['p_dd_joue'].mean():5.1f} %, DD obs {100 * x['y'].mean():5.1f} %")

    # ------------------------------------------------------- 4. modèle contre marché
    L += ["", "4. MODÈLE CONTRE MARCHÉ (probabilité implicite brute 1/cote, marge incluse, moyenne des opérateurs)", ""]
    lignes = []
    for x in jou.itertuples():
        d0 = pd.Timestamp(x.slate_date).normalize()
        c = cotes.get(d0)
        cle = normaliser_nom(x.player_name)
        if c is None or cle not in c.index:
            continue
        v = c.loc[cle].dropna().astype(float)
        if len(v):
            lignes.append({"p": x.p_dd_joue, "y": x.y, "impl": float((1 / v).mean()), "pid": x.player_id, "seg": x.seg,
                           "cote": float(v.max()), "n_books": len(v)})
    M = pd.DataFrame(lignes)
    if len(M) >= MIN_N:
        ll = lambda p, y: float(-np.mean(y * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(1 - np.clip(p, 1e-6, 1 - 1e-6))))
        L.append(f"  {len(M)} joueurs avec au moins une cote : P modèle moy {100 * M['p'].mean():.2f} %, implicite moy "
                 f"{100 * M['impl'].mean():.2f} %, DD obs {100 * M['y'].mean():.2f} %.")
        L.append(f"  Perte log : modèle {ll(M['p'], M['y']):.4f}, marché brut {ll(M['impl'], M['y']):.4f} "
                 f"(le marché est gonflé par la marge : la comparaison lui est défavorable).")
        M["ecart"] = M["p"] - M["impl"]
        L += ["", "  DD réalisé selon l'écart (P modèle − implicite) :", f"  {'écart':<18}{'n':>5}{'P modèle':>10}{'implicite':>10}{'DD obs':>8}"]
        for lo, hi in ((-1, -.1), (-.1, -.03), (-.03, .0), (0, .03), (.03, .1), (.1, 1)):
            x = M[(M["ecart"] >= lo) & (M["ecart"] < hi)]
            if len(x):
                L.append(f"  [{100 * lo:>+4.0f} ; {100 * hi:>+4.0f}[ pt {len(x):>5}{100 * x['p'].mean():>10.1f}{100 * x['impl'].mean():>10.1f}"
                         f"{100 * x['y'].mean():>8.1f}" + ("   (n < 30)" if len(x) < MIN_N else ""))
        L.append("  Lecture : si le modèle bat le marché, le DD obs doit suivre P dans les lignes à écart positif, pas l'implicite.")

    # ------------------------------------------------------- 5. prix : opérateurs
    L += ["", "5. PRIX DES OPÉRATEURS", ""]
    tout = []
    for d0, c in cotes.items():
        c = c.copy(); c["date"] = d0; tout.append(c.reset_index())
    T = pd.concat(tout, ignore_index=True) if tout else pd.DataFrame()
    if len(T):
        both = T.dropna(subset=["winamax", "unibet"])
        if len(both):
            L.append(f"  Winamax contre Unibet, {len(both)} joueurs cotés des deux côtés : Winamax plus haut "
                     f"{100 * (both['winamax'] > both['unibet']).mean():.0f} % du temps, Unibet {100 * (both['unibet'] > both['winamax']).mean():.0f} %, "
                     f"égal {100 * (both['winamax'] == both['unibet']).mean():.0f} %.")
        for nom, m in (("Winamax", T["winamax"].notna()), ("Unibet", T["unibet"].notna()), ("Betclic", T["betclic"].notna()), ("bet365", T["bet365"].notna())):
            L.append(f"    {nom:<8} {int(m.sum()):>4} cotes ; plus de 10 : {int((T.loc[m, nom.lower()] >= 10).sum())}")
        # prix par défaut : valeurs exactes très répandues chez Unibet / Winamax
        for nom, col, seuil in (("Unibet", "unibet", 14.5), ("Winamax", "winamax", 25.0)):
            x = T[col].dropna()
            L.append(f"    {nom} : {int((x >= seuil).sum())} cotes >= {seuil:g} sur {len(x)} ; valeurs les plus fréquentes : "
                     + ", ".join(f"{v:g} ({k}x)" for v, k in x.value_counts().head(4).items()))
        # taux de DD réel aux longs prix
        res = []
        for x in jou.itertuples():
            c = cotes.get(pd.Timestamp(x.slate_date).normalize())
            cle = normaliser_nom(x.player_name)
            if c is None or cle not in c.index:
                continue
            for b in ("winamax", "unibet", "betclic", "bet365"):
                v = c.at[cle, b]
                if pd.notna(v):
                    res.append({"book": b, "cote": float(v), "y": x.y, "p": x.p_dd_joue, "pid": x.player_id})
        Z = pd.DataFrame(res)
        if len(Z):
            L += ["", "  DD réalisé par tranche de cote (tous opérateurs) contre 1/cote moyen :",
                  f"  {'cote':<10}{'n':>6}{'1/cote':>9}{'P modèle':>10}{'DD obs':>8}"]
            for lo, hi in ((1, 2), (2, 4), (4, 8), (8, 14), (14, 100)):
                x = Z[(Z["cote"] >= lo) & (Z["cote"] < hi)]
                if len(x):
                    L.append(f"  [{lo:>3} ; {hi:>3}[ {len(x):>6}{100 * (1 / x['cote']).mean():>9.1f}{100 * x['p'].mean():>10.1f}{100 * x['y'].mean():>8.1f}"
                             + ("   (n < 30)" if len(x) < MIN_N else ""))

    # ------------------------------------------------------- 6. début de saison
    L += ["", "6. EFFET DE DÉBUT DE SAISON (nombre de matchs 2026-27 déjà joués par le joueur avant la soirée)", ""]
    con = duckdb.connect(str(config.DB_PATH), read_only=True)
    pg = con.execute("SELECT player_id, game_date FROM player_game WHERE season = ? AND season_type = 'RS' AND minutes > 0",
                     [config.SEASONS[-1]]).df()
    con.close()
    pg["game_date"] = pd.to_datetime(pg["game_date"])
    nb = {(pid, d0): int((pg[(pg["player_id"] == pid)]["game_date"] < d0).sum())
          for pid, d0 in {(int(a), pd.Timestamp(b).normalize()) for a, b in zip(jou["player_id"], jou["slate_date"])}}
    jou["deja"] = [nb[(int(a), pd.Timestamp(b).normalize())] for a, b in zip(jou["player_id"], jou["slate_date"])]
    for nom, m in (("0 match déjà joué", jou["deja"] == 0), ("1 match", jou["deja"] == 1), ("2 matchs ou plus", jou["deja"] >= 2)):
        d = jou[m]
        if len(d) >= MIN_N:
            L.append(f"  {nom:<20} n = {len(d):>4}, P moy {100 * d['p_dd_joue'].mean():5.2f} %, DD obs {100 * d['y'].mean():5.2f} %, "
                     f"{fmt_biais(d['p_dd_joue'], d['y'], d['player_id'])}")
        else:
            L.append(f"  {nom:<20} n = {len(d)} : trop peu.")
    txt = "\n".join(L)
    print(txt)
    (config.REPORTS_DIR / "bilan_analyse.txt").write_text(txt + "\n", encoding="utf-8")
    print(f"\n-> {config.REPORTS_DIR / 'bilan_analyse.txt'}")
    P.to_csv(config.REPORTS_DIR / "bilan_candidats.csv", index=False)


if __name__ == "__main__":
    main()
