"""Bilan d'une carte jouée : complète `slate_prediction` avec le résultat réel.

    python scripts/run_slate_bilan.py 2026-08-05

Lit les lignes déjà enregistrées par `run_slate_pregame.py` pour cette date,
les rapproche du box score réel (`player_game`, une fois `run_ingest.py`
relancé après les matchs), écrit les colonnes de résultat, et publie UN
SEUL rapport cumulé (`reports/<ligue>/bilan_historique.txt`, réécrit à chaque
lancement — pas un fichier par soirée, sur demande de l'auteur le 08/08/2026 :
un fichier par nuit devenait vite du brouillon). Idempotent : relancer
après une correction d'ingestion met juste à jour les mêmes lignes.

RAPPEL. Le volume cumulé grossit soirée après soirée, mais reste petit
longtemps (quelques centaines de lignes ne couvrent que quelques semaines
de saison régulière) : ce rapport décrit ce qui s'est passé, il ne prouve
rien sur la calibration tant que l'échantillon est petit. Voir
`docs/ETAT_WNBA.md` avant de tirer une conclusion d'une série de bilans.
"""

import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.analysis import calibration as C


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    date = pd.Timestamp(sys.argv[1])

    con = db.connect()
    db.init_schema(con)
    pred = con.execute(
        "SELECT * FROM slate_prediction WHERE slate_date = ?", [date.date()]).df()
    if pred.empty:
        con.close()
        raise SystemExit(
            f"Aucune ligne dans slate_prediction pour le {date.date()} — "
            f"lancer run_slate_pregame.py pour cette date d'abord.")

    reel = con.execute(
        "SELECT player_id, minutes, pts, reb, ast FROM player_game "
        "WHERE season_type = 'RS' AND game_date = ?", [date.date()]).df()
    if reel.empty:
        con.close()
        raise SystemExit(
            f"Aucun box score pour le {date.date()} en base — le(s) match(s) "
            f"ne sont pas encore joués, ou run_ingest.py n'a pas tourné depuis.")

    reel["dd_reel"] = (((reel["pts"] >= config.DD_THRESHOLD).astype(int)
                       + (reel["reb"] >= config.DD_THRESHOLD).astype(int)
                       + (reel["ast"] >= config.DD_THRESHOLD).astype(int)) >= 2)
    reel = reel.rename(columns={"minutes": "minutes_reel", "pts": "pts_reel",
                                "reb": "reb_reel", "ast": "ast_reel"})

    # `db.upsert` remplace la ligne ENTIÈRE (delete + insert) : repartir de
    # `pred` (déjà toutes les colonnes du schéma) et y fusionner le résultat,
    # plutôt que de n'upserter que les colonnes de résultat -- ça écraserait
    # silencieusement player_name/team_abbr/P(DD)/... à NULL. Bug réel trouvé
    # en écrivant ce script, corrigé avant le premier vrai bilan.
    outcome_cols = ["minutes_reel", "pts_reel", "reb_reel", "ast_reel", "dd_reel"]
    merged = pred.drop(columns=outcome_cols).merge(
        reel[["player_id", *outcome_cols]], on="player_id", how="left")
    merged["bilan_at"] = pd.NaT
    merged.loc[merged["dd_reel"].notna(), "bilan_at"] = pd.Timestamp.now()

    n = db.upsert(con, "slate_prediction", merged[pred.columns.tolist()],
                 ["slate_date", "player_id"])
    con.close()

    manquantes = merged[merged["dd_reel"].isna()]
    jouees = merged.dropna(subset=["dd_reel"]).copy()
    print(f"{n} lignes mises à jour pour le {date.date()} "
         f"({len(jouees)} jouées, {len(manquantes)} sans box score réel)")

    # --- historique complet, toutes les soirées déjà bilantées --------------
    con = db.connect(read_only=True)
    toutes = con.execute(
        "SELECT * FROM slate_prediction WHERE bilan_at IS NOT NULL "
        "ORDER BY slate_date, p_dd DESC").df()
    # suivi par joueur : soirées où le joueur a joué ; un absent (pari
    # remboursé) en est exclu, P(DD | joue) (DECISIONS 2026-10-03)
    suivi = C.suivi_par_joueur(con.execute("SELECT * FROM slate_prediction").df())
    n_versions = con.execute(
        "SELECT COUNT(DISTINCT model_version) FROM slate_prediction "
        "WHERE bilan_at IS NOT NULL").fetchone()[0]
    con.close()

    L = ["=" * 100, "BILAN HISTORIQUE — mis à jour "
        f"{pd.Timestamp.now():%Y-%m-%d %H:%M}", "=" * 100, ""]

    n_nuits = toutes["slate_date"].nunique()
    n_total = len(toutes)
    if n_total:
        toutes["dd_reel_i"] = toutes["dd_reel"].astype(int)
        p_moy_g = float(toutes["p_dd"].mean())
        obs_g = float(toutes["dd_reel_i"].mean())
        val_g = toutes[toutes["is_value"] == True]  # noqa: E712
        n_val_g = len(val_g)
        n_val_win_g = int(val_g["dd_reel_i"].sum()) if n_val_g else 0
        L += [f"{n_nuits} soirée(s), {n_total} évaluations, depuis "
             f"{pd.Timestamp(toutes['slate_date'].min()).date()} jusqu'au "
             f"{pd.Timestamp(toutes['slate_date'].max()).date()}",
             "",
             "ATTENTION — À NE PAS SUR-INTERPRÉTER (règle 9 des règles d'ingénierie du projet) : "
             "l'échantillon reste petit tant qu'on n'a pas plusieurs semaines "
             "de saison cumulées. Les chiffres ci-dessous DÉCRIVENT, ils ne "
             "PROUVENT rien sur la calibration.",
             "",
             f"P(DD) moyen prédit (toutes soirées) : {100*p_moy_g:.1f} % | "
             f"DD observés : {toutes['dd_reel_i'].sum()}/{n_total} ({100*obs_g:.1f} %)",
             f"Lignes value cumulées : {n_val_g} | gagnées : {n_val_win_g} "
             f"({100*n_val_win_g/n_val_g:.0f} %)" if n_val_g else
             "Lignes value cumulées : 0",
             "",
             "--- Détail par soirée ---",
             f"{'date':<12}{'n éval.':>9}{'P(DD) préd.':>13}{'DD obs.':>10}"
             f"{'value (G/P)':>13}"]
        for d, g in toutes.groupby("slate_date"):
            gi = g["dd_reel_i"]
            v = g[g["is_value"] == True]  # noqa: E712
            gagnes = int(v["dd_reel_i"].sum()) if len(v) else 0
            vp = f"{gagnes}G/{len(v)-gagnes}P" if len(v) else "—"
            L.append(f"{str(pd.Timestamp(d).date()):<12}{len(g):>9}"
                     f"{100*g['p_dd'].mean():12.1f}%"
                     f"{f'{gi.sum()}/{len(g)}':>10}{vp:>13}")
        L.append("")

    # --- suivi cumulé par joueur, marqueurs ★ / ✗ (informatifs) -------------
    if len(suivi):
        marques = suivi[suivi["marqueur"] != ""]
        n_croix = int((marques["marqueur"] == "✗").sum())
        hasard = math.erfc(config.SUIVI_Z_SEUIL / math.sqrt(2))
        L += ["--- Suivi par joueur (soirées jouées, P(DD | joue) ; absents exclus : pari remboursé) ---",
             f"★ = aucun biais détectable, ✗ = biais détecté (|z| ≥ "
             f"{config.SUIVI_Z_SEUIL}), rien sous {config.SUIVI_MIN_EVALUATIONS} "
             f"évaluations. Critère : docs/DECISIONS.md, 2026-10-01.",
             f"RAPPEL 1 — ≈ {100*hasard:.0f} % de ✗ attendus par pur hasard : "
             f"{n_croix} ✗ sur {len(marques)} joueurs marqués, "
             f"≈ {hasard*len(marques):.1f} attendus sous calibration parfaite.",
             f"RAPPEL 2 — versions du modèle mélangées ({n_versions} distincte(s)) : "
             f"un biais peut venir d'une version déjà corrigée.",
             "Informatif uniquement : n'entre dans aucun calcul, ne filtre aucun pari.",
             "",
             f"{'joueur':<24}{'n':>5}{'écart':>9}{'± IC95':>9}{'z':>8}{'':>3}"]
        for _, r in suivi.sort_values(["n", "z"], ascending=[False, True]).iterrows():
            nom = str(r.get("player_name") or r["player_id"])[:23]
            L.append(f"{nom:<24}{r['n']:5d}{100*r['ecart']:+8.1f}pt"
                     f"{100*r['ic95']:7.1f}pt{r['z']:+8.2f}{r['marqueur']:>3}")
        L.append("")

    # --- détail complet de la dernière soirée traitée -----------------------
    L += [f"--- Détail complet — {date.date()} ---", ""]
    if len(manquantes):
        L.append(f"{len(manquantes)} joueuse(s) évaluée(s) sans box score réel "
                 f"(DNP réel ou non appariée) :")
        for _, r in manquantes.iterrows():
            L.append(f"    {r['player_name']}")
        L.append("")

    if len(jouees):
        jouees["dd_reel_i"] = jouees["dd_reel"].astype(int)
        jouees["ecart_min"] = jouees["minutes_reel"] - jouees["minutes_prevues"]
        p_moy = float(jouees["p_dd"].mean())
        obs = float(jouees["dd_reel_i"].mean())
        L += [f"P(DD) moyen prédit : {100*p_moy:.1f} % | DD observés : "
             f"{jouees['dd_reel_i'].sum()}/{len(jouees)} ({100*obs:.1f} %)",
             f"écart minutes (réel - prévu) : moyen {jouees['ecart_min'].mean():+.1f} min, "
             f"|max| {jouees['ecart_min'].abs().max():.1f} min",
             ""]

        val = jouees[jouees["is_value"] == True]  # noqa: E712
        if len(val):
            L.append(f"--- lignes VALUE ({len(val)}) ---")
            for _, r in val.sort_values("p_dd", ascending=False).iterrows():
                res = "GAGNÉ" if r["dd_reel"] else "PERDU"
                L.append(f"  {r['player_name']:<22} P(DD) préd. {100*r['p_dd']:5.1f}% | "
                         f"cote mini {r['cote_mini']:.2f} vs cote carte {r['cote_carte']:.2f} | "
                         f"réel {int(r['pts_reel'])}/{int(r['reb_reel'])}/{int(r['ast_reel'])} "
                         f"-> {res}")
            L.append("")

        L.append(f"{'joueuse':<22}{'éq':>4}{'adv':>5}{'P(DD)':>8}{'min prév':>10}"
                 f"{'min réel':>10}{'pts/reb/ast':>14}{'DD':>5}")
        L.append("-" * 78)
        for _, r in jouees.sort_values("p_dd", ascending=False).iterrows():
            pra = f"{int(r['pts_reel'])}/{int(r['reb_reel'])}/{int(r['ast_reel'])}"
            L.append(f"{r['player_name']:<22}{r['team_abbr']:>4}{r['opp_abbr']:>5}"
                     f"{100*r['p_dd']:7.1f}%{r['minutes_prevues']:10.1f}"
                     f"{r['minutes_reel']:10.1f}{pra:>14}"
                     f"{'OUI' if r['dd_reel'] else '':>5}")

    rapport = "\n".join(L)
    print(rapport)
    out = config.REPORTS_DIR / "bilan_historique.txt"
    out.write_text(rapport, encoding="utf-8")
    print(f"\n(bilan écrit dans {out})")


if __name__ == "__main__":
    main()
