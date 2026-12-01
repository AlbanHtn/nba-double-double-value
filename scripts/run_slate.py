"""La liste du soir : pour chaque joueur, P(DD) et la cote minimale à exiger.

    python scripts/run_slate.py                # dernière soirée disponible
    python scripts/run_slate.py 2026-03-14     # une soirée précise

Sortie pensée pour l'usage réel décrit par l'auteur : on ne saisit PAS les cotes
pour décider. Le modèle publie un seuil, on le compare à ce qu'affiche
l'opérateur.

RAPPEL QUI N'EST PAS UN DÉTAIL. Ce seuil dispense de saisir les cotes pour
DÉCIDER, pas pour MESURER. Le CLV reste le KPI de pilotage et exige la cote
réellement prise ET la cote de clôture, enregistrées dans la table `bet`. Sans
ça : pas de CLV, pas de validation d'edge, pas de mise réelle
(docs/PRE_REGISTRATION_NBA.md §4).

LIMITE DE CETTE VERSION. La composition des équipes est lue dans le box score
du match, donc connue après coup. Toutes les PROBABILITÉS sont estimées sans
regarder le futur — vérifié au bit près par test_pipeline_synthetic.py — mais
la LISTE des joueurs, elle, ne pourra venir que du rapport d'absence officiel
une fois le module `storage` en place.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db, pipeline
from ddvalue.pricing import value as V

# Population à afficher : en dessous, le DD est hors de portée ; au-dessus, il
# est quasi acquis et le marché ne s'y trompera pas.
P_MIN_AFFICHE = 0.05
P_MAX_AFFICHE = 0.75


def main() -> None:
    # La console d'où ce script est lancé (invite Windows, tâche planifiée)
    # n'est pas forcément UTF-8. Sans ce réglage, un nom de joueur accentué
    # (Jokić, Dončić...) fait planter le script en pleine impression de la
    # liste — sur console cp1252 par défaut, reproduit et corrigé le
    # 28/07/2026, même défaut que celui trouvé dans run_all_checks.py.
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    con = db.connect(read_only=True)
    pg = con.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    tg = con.execute("SELECT * FROM team_game WHERE season_type = 'RS'").df()
    con.close()
    if pg.empty:
        raise SystemExit("Base vide — lancer scripts/run_ingest.py d'abord.")

    pg["game_date"] = pd.to_datetime(pg["game_date"])
    tg["game_date"] = pd.to_datetime(tg["game_date"])

    if len(sys.argv) > 1:
        date = pd.Timestamp(sys.argv[1])
        if (pg["game_date"] == date).sum() == 0:
            proches = sorted(pg.loc[pg["game_date"] <= date, "game_date"].unique())
            raise SystemExit(
                f"Aucun match le {date.date()}. Dernière date disponible avant : "
                f"{pd.Timestamp(proches[-1]).date() if proches else 'aucune'}")
    else:
        date = pd.Timestamp(pg["game_date"].max())

    # Rapport d'absence du jour, si ingéré (run_ingest_availability). La
    # version la plus récente fait foi ; predict_slate gère la déduplication.
    con = db.connect(read_only=True)
    try:
        avail = con.execute(
            "SELECT player_id, status, captured_at FROM player_availability "
            "WHERE game_date = ? AND player_id IS NOT NULL", [date.date()]).df()
    except Exception:
        avail = None
    con.close()
    n_av = len(avail) if avail is not None else 0

    slate = pipeline.predict_slate(pg, tg, date, availability=avail)
    if slate.empty:
        raise SystemExit(f"Aucune prédiction possible pour le {date.date()}.")

    noms = pg.drop_duplicates("player_id").set_index("player_id")["player_name"]
    equipes = pg.drop_duplicates("team_id").set_index("team_id")["team_abbr"]
    adv = (pg[pg["game_date"] == date]
           .drop_duplicates(["game_id", "team_id"])
           .set_index(["game_id", "team_id"])["opp_abbr"])

    slate["joueur"] = [noms.get(p, "?") for p in slate["player_id"]]
    slate["equipe"] = [equipes.get(t, "?") for t in slate["team_id"]]
    slate["adv"] = [adv.get((g, t), "?")
                    for g, t in zip(slate["game_id"], slate["team_id"])]

    aff = slate[(slate["p_dd"] >= P_MIN_AFFICHE)
                & (slate["p_dd"] <= P_MAX_AFFICHE)].copy()
    aff = aff.sort_values("p_dd", ascending=False)

    L = ["=" * 100,
         f"LISTE DU SOIR — {date.date()}",
         "=" * 100, "",
         f"{slate['game_id'].nunique()} matchs | {len(slate)} joueurs évalués | "
         f"{len(aff)} dans la fenêtre {100*P_MIN_AFFICHE:.0f}-"
         f"{100*P_MAX_AFFICHE:.0f} %",
         f"rapport d'absence : {n_av} lignes appariées pour cette date"
         if n_av else "rapport d'absence : AUCUN — P(joue) = 1 pour tous", "",
         "  « cote mini » = cote à partir de laquelle le pari devient value.",
         "  Une seule colonne suffit : sur des marges réalistes, c'est",
         "  l'espérance qui contraint, pas l'edge, et le seuil vaut alors",
         "  1/P(DD) quel que soit l'overround. La colonne « ov » signale les",
         "  rares cas où l'hypothèse de marge change le seuil.", "",
         f"  {'joueur':<22}{'éq':>4}{'adv':>5}{'arch':>10}{'st':>4}{'P(j)':>6}"
         f"{'min':>7}{'±':>5}"
         f"{'pts':>6}{'reb':>6}{'ast':>6}{'P(DD)':>8}{'indép':>7}{'écart':>7}"
         f"{'cote mini':>11}{'ov':>4}",
         "  " + "-" * 116]

    ST_COURT = {"OUT": "OUT", "DOUBTFUL": "D", "QUESTIONABLE": "Q",
                "PROBABLE": "P", "AVAILABLE": "A"}
    for _, r in aff.iterrows():
        seuils = [V.min_odds_for_value(float(r["p_dd"]), ov)
                  for ov in (1.04, 1.08, 1.12)]
        valides = [s for s in seuils if s is not None]
        cote = f"{max(valides):.2f}" if valides else "—"
        sensible = "!" if (len(valides) < 3
                           or (valides and max(valides) - min(valides) > 0.01)) else ""
        L.append(
            f"  {str(r['joueur'])[:21]:<22}{r['equipe']:>4}{r['adv']:>5}"
            f"{str(r['archetype']):>10}"
            f"{ST_COURT.get(r['status'], '—') if r['status'] else '—':>4}"
            f"{r['p_joue']:6.2f}"
            f"{r['minutes_prevues']:7.1f}{r['sigma']:5.1f}"
            f"{100*r['p_pts']:5.0f}%{100*r['p_reb']:5.0f}%{100*r['p_ast']:5.0f}%"
            f"{100*r['p_dd']:7.1f}%{100*r['p_dd_indep']:6.1f}%"
            f"{r['ecart_pt']:+7.2f}{cote:>11}{sensible:>4}")

    # --- ce que le book raterait s'il multipliait ses marginales -----------
    gros = aff[aff["ecart_pt"] >= config.VALUE_THRESHOLD_PP]
    L += ["", "-" * 106,
          f"  {len(gros)} joueur(s) sur {len(aff)} où l'écart copule − "
          f"indépendance atteint {config.VALUE_THRESHOLD_PP} pt.",
          f"  écart médian {aff['ecart_pt'].median():+.2f} pt | "
          f"maximum {aff['ecart_pt'].max():+.2f} pt | "
          f"minimum {aff['ecart_pt'].min():+.2f} pt", ""]

    # L'écart change de SIGNE selon l'archétype : c'est une conséquence
    # directe des corrélations mesurées, pas un artefact.
    L += ["  Écart moyen par archétype — noter les changements de signe :"]
    for a, g in aff.groupby("archetype"):
        L.append(f"    {str(a):<12} n={len(g):3d}   "
                 f"écart moyen {g['ecart_pt'].mean():+.2f} pt")
    L += ["",
          "  Chez les intérieurs, points et rebonds montent ensemble : la",
          "  copule majore l'indépendance. Chez les meneurs, la corrélation",
          "  points-passes mesurée est légèrement NÉGATIVE, donc la copule",
          "  minore. Un book qui multiplierait ses marginales se tromperait",
          "  dans les deux sens, mais pas du même côté du marché.",
          "",
          "  Rappel : tout ceci suppose que le book price en multipliant ses",
          "  marginales. Tant qu'aucune cote DD n'est observée, c'est une",
          "  hypothèse sur sa méthode, pas une mesure de son erreur.", ""]

    rapport = "\n".join(L)
    print(rapport)
    out = config.REPORTS_DIR / f"slate_{date.date()}.txt"
    out.write_text(rapport, encoding="utf-8")
    print(f"(liste écrite dans {out})")


if __name__ == "__main__":
    main()
