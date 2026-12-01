"""Combien vaut une minute de jeu, en points de probabilité de double-double ?

Chiffre de cadrage, pas un modèle. Aucun ajustement, aucune régression : la
fréquence observée de DD par tranche de minutes, sur les vraies données.

Sa raison d'être : arbitrer l'effort entre les briques du module `minutes`.
Tant qu'on ignore ce que coûte une minute d'erreur, on ne sait pas si une
amélioration de la prédiction des minutes vaut le seuil de value visé (2 pt)
ou le noie. Ce script transforme une intuition en contrainte chiffrée.

Deux sorties utilisées ailleurs dans le projet :
- la pente locale sur le segment GO de l'Exp0 (`big`, 20-34 min), qui donne
  l'ordre de grandeur pt de P(DD) par minute ;
- le plancher minimal d'ajustement économiquement audible, en minutes, obtenu
  en divisant le seuil de value par cette pente. C'est la justification du
  paramètre `config.MIN_BUMP_SHRUNK_MINUTES` — il n'est pas choisi à la main.

La courbe est en S : convexe en bas, concave en haut. Conséquence directe pour
la suite du pipeline : la probabilité moyenne n'est PAS la probabilité de la
moyenne. Un joueur prédit à 28 min à ±3 près et le même à ±7 près n'ont pas le
même P(DD). C'est la raison chiffrée pour laquelle le module doit sortir une
distribution et non un scalaire.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.analysis import exp0_dependence as exp0

# Bandes de minutes pour la lecture descriptive. Volontairement larges : on
# cherche la forme de la courbe, pas une estimation fine.
BANDS = [0, 16, 20, 24, 28, 32, 36, 48]

# Segment sur lequel la pente locale est estimée — c'est le périmètre GO de
# l'Expérience 0 (archétype `big`, tranche 20-34 min), donc le seul endroit où
# la sensibilité a une conséquence économique.
SLOPE_ARCHETYPE = "big"
SLOPE_MIN, SLOPE_MAX = 20.0, 34.0
SLOPE_MIN_N_PER_MINUTE = 100  # minutes entières trop peu peuplées : écartées


def main() -> None:
    con = db.connect(read_only=True)
    games = db.load_player_games(con)
    con.close()
    if games.empty:
        raise SystemExit("Base vide — lancer scripts/run_ingest.py d'abord.")

    res = exp0.run(games)
    d = res["games"]

    lines = ["=" * 74,
             "SENSIBILITÉ DU P(DD) AUX MINUTES JOUÉES",
             "=" * 74, "",
             f"n lignes joueur-match : {len(d)}",
             f"seuil DD : {config.DD_THRESHOLD} (deux catégories sur trois)", ""]

    # --- 1. Courbe descriptive par archétype -------------------------------
    for arch in sorted(d["archetype"].unique()):
        sub = d[d["archetype"] == arch]
        band = pd.cut(sub["minutes"], BANDS)
        tab = sub.groupby(band, observed=True).agg(
            n=("f_dd", "size"), p_dd=("f_dd", "mean"))
        lines.append(f"--- archétype '{arch}' (n={len(sub)}) ---")
        lines.append("  minutes        n    P(DD)")
        for b, r in tab.iterrows():
            lines.append(f"  {str(b):>10}  {int(r['n']):5d}   {100*r['p_dd']:5.1f} %")
        lines.append("")

    # --- 2. Pente locale sur le segment GO ---------------------------------
    seg = d[(d["archetype"] == SLOPE_ARCHETYPE)
            & (d["minutes"] >= SLOPE_MIN) & (d["minutes"] <= SLOPE_MAX)]
    per_min = seg.groupby(seg["minutes"].round())["f_dd"].agg(["mean", "size"])
    per_min = per_min[per_min["size"] >= SLOPE_MIN_N_PER_MINUTE]
    if len(per_min) < 3:
        raise SystemExit("Trop peu de minutes entières peuplées pour une pente.")
    slope = float(np.polyfit(per_min.index.values, per_min["mean"].values, 1)[0])
    slope_pp = 100.0 * slope

    lines += ["=" * 74,
              f"PENTE LOCALE — archétype '{SLOPE_ARCHETYPE}', "
              f"{SLOPE_MIN:.0f}-{SLOPE_MAX:.0f} min (n={len(seg)})",
              "=" * 74, "",
              f"  {slope_pp:.2f} point de P(DD) par minute de jeu", ""]

    floor = config.VALUE_THRESHOLD_PP / slope_pp
    lines += [f"  seuil de value visé            : {config.VALUE_THRESHOLD_PP:.1f} pt",
              f"  ajustement minimal audible     : {floor:.2f} min",
              f"  valeur retenue dans config.py  : "
              f"{config.MIN_BUMP_SHRUNK_MINUTES:.2f} min", ""]

    # --- 3. Ce que coûtent les erreurs actuelles du module minutes ---------
    lines += ["=" * 74, "MISE EN PERSPECTIVE", "=" * 74, ""]
    for label, err in [("RMSE baseline figée saison N-1 (état initial)", 8.34),
                       ("RMSE baseline glissante (état actuel)", 7.17),
                       ("sigma médian de la distribution de minutes", 7.01),
                       ("effet de remplacement réel mesuré", 1.40)]:
        lines.append(f"  {label:<45} {err:5.2f} min "
                     f"-> {slope_pp*err:5.1f} pt de P(DD)")
    lines += ["",
              "  Lecture : l'erreur de baseline domine l'effet de remplacement",
              "  d'un ordre de grandeur — d'où l'ordre de traitement retenu,",
              "  couverture et dispersion AVANT raffinement de l'élasticité.",
              "",
              "  Le sigma est du même ordre que le RMSE, ce qui est le signe",
              "  d'une incertitude honnêtement estimée et non d'un modèle qui",
              "  se croit précis. C'est cette largeur, et pas la moyenne seule,",
              "  que le module `marginals` devra propager jusqu'au seuil de 10.", ""]

    report = "\n".join(lines)
    print(report)
    out = config.REPORTS_DIR / "minutes_sensitivity_report.txt"
    out.write_text(report, encoding="utf-8")
    print(f"(rapport écrit dans {out})")


if __name__ == "__main__":
    main()
