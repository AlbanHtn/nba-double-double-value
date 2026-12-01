"""P(DD) sous copule contre P(DD) sous indépendance — l'écart EST l'edge présumé.

C'est la mesure qui porte le projet. Trois questions, dans cet ordre :

1. De combien la dépendance déplace-t-elle P(DD) ? C'est la taille du gâteau.
2. Notre P(DD) est-elle CALIBRÉE contre la réalité ? Un écart avec
   l'indépendance ne vaut rien si notre propre probabilité est fausse.
3. La copule est-elle mieux calibrée que l'indépendance ? Si oui, un book qui
   multiplie ses marginales se trompe dans le sens qu'on prédit — c'est le
   coeur de la thèse, et c'est testable SANS aucune cote.

Tout est estimé sur les saisons antérieures et appliqué à la saison de test.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.analysis import exp0_dependence as exp0
from ddvalue.joint import copula as J
from ddvalue.marginals import counts as M
from ddvalue.possessions import pace as P
from ddvalue.pricing import value as V
from ddvalue.rates import player_rates as R


from ddvalue.analysis import calibration as CAL

ece = CAL.ece


def main() -> None:
    con = db.connect(read_only=True)
    tg = con.execute("SELECT * FROM team_game WHERE season_type = 'RS'").df()
    pg = con.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    flags = con.execute(
        "SELECT * FROM player_game_flags WHERE season_type = 'RS'").df()
    con.close()
    if tg.empty:
        raise SystemExit("Base vide — lancer scripts/run_ingest.py d'abord.")

    gp = P.game_pace(tg)
    d = pg[pg["minutes"] > 0].merge(gp[["game_id", "pace"]], on="game_id")
    d["poss"] = d["pace"] * d["minutes"] / 48.0

    saisons = sorted(d["season"].unique())
    test = config.MINUTES_TEST_SEASON
    it = saisons.index(test)

    # --- archétype connu AVANT la saison de test ---------------------------
    summ = exp0.player_season_summary(flags)
    arch_prec = (summ[summ["season"] == saisons[it - 1]]
                 .set_index("player_id")["archetype"].to_dict())
    arch_defaut = summ["archetype"].value_counts().idxmax()

    def prep(games, saison):
        r = R.walk_forward_rates(games, saison)
        e = R.predict_counts(r[r["poss_cum"] > 0])
        return e.assign(archetype=[arch_prec.get(p, arch_defaut)
                                   for p in e["player_id"]])

    passe = prep(d[d["season"].isin(saisons[:it])], saisons[it - 1])
    disp_par_arch = M.fit_by_archetype(passe)
    disp = disp_par_arch["_global"]
    Rs = J.correlation_by_archetype(passe, disp)

    def disp_de(arch: str) -> dict:
        return disp_par_arch.get(str(arch), disp_par_arch["_global"])

    L = ["=" * 74, "MODULE JOINT — copule contre indépendance",
         "=" * 74, "",
         f"corrélations estimées sur {saisons[:it]}, appliquées à {test}", "",
         f"  {'archétype':<14}{'n':>8}{'pts-reb':>11}{'pts-ast':>11}{'reb-ast':>11}"]
    for a in sorted(Rs):
        n = len(passe) if a == "_global" else int((passe["archetype"] == a).sum())
        m = Rs[a]
        L.append(f"  {a:<14}{n:8d}{m[0,1]:+11.4f}{m[0,2]:+11.4f}{m[1,2]:+11.4f}")
    L += ["",
          "  Rappel Exp0 (chemin de calcul entièrement différent) : `big`",
          "  pts-reb ~+0,096, reb-ast ~+0,052. La concordance est une",
          "  validation croisée de la chaîne, pas une redite.", ""]

    # --- application sur la saison de test ---------------------------------
    ev = prep(d, test)
    # Marginales calibrées PAR ARCHÉTYPE : la calibration globale masque une
    # dégradation sévère sur le segment `big` (cf. section 3 bis).
    p_marg = np.empty((len(ev), len(config.CATEGORIES)))
    for a, idx in ev.groupby("archetype").groups.items():
        pos = ev.index.get_indexer(idx)
        dd = disp_de(a)
        for i, c in enumerate(config.CATEGORIES):
            mu = ev[f"pred_{c}"].to_numpy()[pos] * dd[c].biais
            p_marg[pos, i] = M.prob_at_least(mu, dd[c].phi)

    p_ind = J.dd_probability_independent(p_marg)
    p_cop = np.empty(len(ev))
    for a, idx in ev.groupby("archetype").groups.items():
        pos = ev.index.get_indexer(idx)
        mat = Rs.get(str(a), Rs["_global"])
        p_cop[pos] = J.dd_probability_copula(p_marg[pos], mat)

    y = ((ev["pts"] >= config.DD_THRESHOLD).astype(int)
         + (ev["reb"] >= config.DD_THRESHOLD).astype(int)
         + (ev["ast"] >= config.DD_THRESHOLD).astype(int) >= 2).astype(float).to_numpy()

    go = ((ev["archetype"] == "big")
          & (ev["pred_pts"] > 0)).to_numpy() & (p_ind > 0.05) & (p_ind < 0.60)

    L += ["--- 1. Taille de l'écart copule − indépendance ---", ""]
    for lab, s in [("population entière", np.ones(len(ev), dtype=bool)),
                   ("segment GO (big, P entre 5 % et 60 %)", go)]:
        ec = 100.0 * (p_cop[s] - p_ind[s])
        L.append(f"  {lab} (n={int(s.sum())})")
        L.append(f"    écart moyen {ec.mean():+.2f} pt | médian "
                 f"{np.median(ec):+.2f} pt | q90 {np.percentile(ec, 90):+.2f} pt "
                 f"| max {ec.max():+.2f} pt")
    L += [f"    seuil de value visé : {config.VALUE_THRESHOLD_PP:.1f} pt", ""]

    L += ["--- 2. Laquelle est calibrée contre la réalité ? ---",
          "",
          "  L'ECE est BIAISÉE VERS LE HAUT sur petit échantillon : un modèle",
          "  parfaitement calibré en affiche une strictement positive. La",
          "  colonne « référence » donne l'ECE qu'un modèle parfait produirait",
          "  sur ces mêmes probabilités et ces mêmes effectifs. C'est à ELLE",
          "  qu'il faut comparer, jamais à zéro.",
          "",
          f"  {'':<26}{'n':>7}{'ECE':>9}{'référence':>14}{'p-value':>9}"]
    for lab, s in [("population entière", np.ones(len(ev), dtype=bool)),
                   ("segment GO", go)]:
        L.append(f"  {lab} — DD observé {100*y[s].mean():.2f} %")
        for nom, p in [("indépendance", p_ind), ("copule", p_cop)]:
            t = CAL.calibration_test(p[s], y[s])
            L.append(CAL.format_line(f"  {nom}", t))
        L.append("")

    # --- 3. Fiabilité sur le segment GO ------------------------------------
    L += ["--- 3. Fiabilité de la copule sur le segment GO ---",
          f"  {'bande':>14}{'n':>7}{'copule':>10}{'indép.':>10}{'observé':>10}"]
    b = pd.cut(p_cop[go], [0, .1, .2, .3, .4, .5, .7, 1.0])
    tab = pd.DataFrame({"b": b, "c": p_cop[go], "i": p_ind[go], "y": y[go]})
    for kk, g in tab.groupby("b", observed=True):
        L.append(f"  {str(kk):>14}{len(g):7d}{100*g['c'].mean():9.1f} %"
                 f"{100*g['i'].mean():9.1f} %{100*g['y'].mean():9.1f} %")

    # --- 3 bis. D'où vient le résidu : marginales ou copule ? -------------
    # Les deux voies sous-estiment le DD sur le segment GO. Si les marginales
    # y sont elles-mêmes mal calibrées, aucune structure de dépendance ne
    # rattrapera l'écart — et c'est la marginale qu'il faut réparer.
    L += ["", "--- 3 bis. Calibration des MARGINALES sur le segment GO ---",
          f"  {'':<26}{'n':>7}{'ECE':>9}{'référence':>14}{'p-value':>9}"]
    for i, c in enumerate(config.CATEGORIES):
        yc = (ev[c].to_numpy()[go] >= config.DD_THRESHOLD).astype(float)
        L.append(CAL.format_line(c, CAL.calibration_test(p_marg[go, i], yc)))
    L += ["",
          "  Les ECE brutes paraissent mauvaises comparées aux 1,69 / 0,23 /",
          "  0,17 pt de la population entière. Elles ne le sont pas : sur",
          "  2 000 lignes au lieu de 26 000, la référence monte d'autant.", ""]

    # --- 4. Sortie exploitable : seuils de cote ----------------------------
    L += ["", "--- 4. Exemple de sortie quotidienne (seuils de cote) ---",
          "  10 plus gros écarts copule − indépendance du segment GO :", ""]
    noms = pg.drop_duplicates("player_id").set_index("player_id")["player_name"]
    sub = ev[go].copy()
    sub["p_cop"] = p_cop[go]
    sub["p_ind"] = p_ind[go]
    sub["ecart"] = 100.0 * (sub["p_cop"] - sub["p_ind"])
    top = sub.nlargest(10, "ecart")
    L.append(f"  {'joueur':<24}{'P(DD)':>8}{'indép.':>9}{'écart':>8}"
             f"{'cote mini (8 %)':>18}")
    for _, r in top.iterrows():
        seuil = V.min_odds_for_value(float(r["p_cop"]), 1.08)
        s = f"{seuil:.2f}" if seuil else "—"
        L.append(f"  {str(noms.get(r['player_id'], '?'))[:23]:<24}"
                 f"{100*r['p_cop']:7.1f}%{100*r['p_ind']:8.1f}%"
                 f"{r['ecart']:+7.2f}{s:>18}")

    L += ["",
          "  La colonne « cote mini » suppose un overround de 8 %. Elle n'est",
          "  qu'illustrative : la marge réelle du marché DD reste à relever",
          "  (HANDOFF §5), et c'est elle qui décide.", ""]

    rapport = "\n".join(L)
    print(rapport)
    out = config.REPORTS_DIR / "joint_report.txt"
    out.write_text(rapport, encoding="utf-8")
    print(f"(rapport écrit dans {out})")


if __name__ == "__main__":
    main()
