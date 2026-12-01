"""Suivi de l'Expérience 0 — lève les deux réserves sur le verdict mécanique.

Le kill-switch a répondu 1.48 < 1.50 sur la population pertinente agrégée.
Deux problèmes avec l'accepter tel quel :

1. La segmentation montre un delta net (+3.55 pt) concentré sur l'archétype
   'big', bien au-dessus du seuil — l'agrégat le dilue avec des archétypes
   (playmaker, wing) où le signal est faible ou absent.
2. L'ECE des points (1.27 pt) dépasse le seuil de vigilance. Si cette
   miscalibration est concentrée chez les 'big' spécifiquement, le +3.55 pt
   est en partie un artefact de marginale, pas de la dépendance.

Ce script :
  (a) recalcule la calibration des marginales PAR ARCHÉTYPE — répond à (2) ;
  (b) bootstrap par grappe joueur-saison le delta de l'archétype 'big' et de
      la population pertinente globale — donne un IC plus honnête que le SE
      binomial de run_exp0.py, répond à (1).

Ne réutilise pas de fit mis en cache : recalcule depuis la base (quelques
secondes, tout tient en mémoire).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.analysis import exp0_dependence as exp0


def main() -> None:
    con = db.connect(read_only=True)
    games = db.load_player_games(con)
    con.close()
    if games.empty:
        raise SystemExit("Base vide — lancer scripts/run_ingest.py d'abord.")

    res = exp0.run(games)
    d = res["games"]  # contient déjà pc_*, archetype, min_band, p_ind_cond

    lines = ["=" * 74, "SUIVI EXP0 — CALIBRATION PAR ARCHÉTYPE + BOOTSTRAP PAR GRAPPE", "=" * 74, ""]

    # --- (a) Calibration par archétype -------------------------------------
    p_cond = {c: f"pc_{c}" for c in exp0.CATS}
    ece_arch = exp0.ece(d, p_cond, by="archetype")
    lines += [
        "--- ECE des marginales conditionnelles, PAR ARCHÉTYPE ---",
        "Si 'pts' est nettement plus élevé chez 'big' que chez les autres,",
        "le +3.55 pt de ce segment est suspect et doit être traité avec",
        "prudence avant toute décision.",
        "",
        ece_arch.sort_values(["cat", "group"]).to_string(index=False),
        "",
    ]

    # --- (c) Direction du biais : courbe par décile, reb x big -------------
    # L'ECE est une moyenne de valeur absolue : elle dit QUE la calibration
    # est mauvaise, pas si le modèle sous- ou sur-estime. Ça détermine si le
    # +3.55 pt de 'big' est un plancher ou un plafond de l'effet réel.
    detail = exp0.marginal_calibration(
        d, {"reb": "pc_reb", "pts": "pc_pts"}, bins=8, by="archetype"
    )
    big_detail = detail[detail["group"] == "big"].sort_values(["cat", "bucket"])
    lines += [
        "--- (c) Courbe de calibration par décile, archétype 'big' ---",
        "gap_pp > 0 : modèle SOUS-estime (le vrai +3.55pt serait un plancher)",
        "gap_pp < 0 : modèle SUR-estime (le vrai effet serait plus faible)",
        "",
        big_detail[["cat", "bucket", "n", "p_pred", "p_obs", "gap_pp"]]
            .to_string(index=False),
        "",
    ]

    # --- (b) Bootstrap par grappe -------------------------------------------
    rel_mask = ((d["p_ind_cond"] >= config.RELEVANT_P_MIN)
                & (d["p_ind_cond"] <= config.RELEVANT_P_MAX)).values
    big_mask = rel_mask & (d["archetype"] == "big").values

    lines += ["--- Bootstrap par grappe (joueur-saison), 2000 tirages ---", ""]

    for label, mask in [("Population pertinente (ALL)", rel_mask),
                        ("Archétype 'big'", big_mask)]:
        n_players = d.loc[mask, ["player_id", "season"]].drop_duplicates().shape[0]
        boot = exp0.bootstrap_cluster_delta(d, mask, n_boot=2000)
        lo, med, hi = np.percentile(boot, [2.5, 50, 97.5])
        lines.append(
            f"{label:28s}  n_joueur-saisons={n_players:4d}  "
            f"médiane={med:+.2f}pt  IC95%=[{lo:+.2f}, {hi:+.2f}]pt"
        )

    lines += [
        "",
        "Lecture : si la borne basse de l'IC95% du 'big' reste au-dessus de",
        f"{config.KILL_SWITCH_DELTA_PP:.2f} pt (le seuil kill-switch), le signal",
        "sur ce segment est robuste même en tenant compte de la corrélation",
        "intra-joueur-saison — indépendamment du verdict agrégé.",
        "=" * 74,
    ]

    txt = "\n".join(lines)
    print(txt)
    out_path = config.REPORTS_DIR / "exp0_followup_report.txt"
    out_path.write_text(txt, encoding="utf-8")
    print(f"\n(rapport écrit dans {out_path})")


if __name__ == "__main__":
    main()
