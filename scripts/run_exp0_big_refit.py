"""Refit de l'élasticité minutes, dédié à l'archétype 'big'.

Diagnostic du run précédent : la courbe minutes -> probabilité, poolée sur
toute la ligue, produit un biais en S chez 'big' pour pts ET reb (sur-
estimation sous p~0.15-0.30, sous-estimation au-dessus). Signature d'une
élasticité minutes trop plate pour un archétype dont la production réagit
plus fortement à un surcroît de jeu que la moyenne de la ligue (dominée par
wings/gardes dans le pool).

La population pertinente pour 'big' pioche surtout dans les buckets hauts —
justement ceux qui sont sous-estimés. Le p_ind mesuré avec la courbe poolée
est donc probablement trop bas pour ce segment, ce qui gonfle artificiellement
le delta de +3.55pt : une partie de ce chiffre est de la dépendance PAR LES
MINUTES qu'on n'a pas fini d'extraire, pas un résidu au-delà des minutes.

Ce script refait le fit uniquement sur les lignes 'big', sur EXACTEMENT la
même population (même filtre de pertinence) qu'avant — pour isoler l'effet
du changement de courbe sans changer l'échantillon.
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
    d = res["games"]

    big_df = d[d["archetype"] == "big"].reset_index(drop=True)

    lines = ["=" * 74, "REFIT ÉLASTICITÉ MINUTES — DÉDIÉ ARCHÉTYPE 'BIG'", "=" * 74, "",
             f"n lignes 'big' utilisées pour le refit : {len(big_df)}", ""]

    # --- Refit minutes-elasticity sur 'big' uniquement ----------------------
    for cat in exp0.CATS:
        fit = exp0.fit_minutes_effect(big_df, cat)
        big_df[f"pc_{cat}_arch"] = exp0.recalibrate(big_df, cat, fit["params"])

    # --- La courbe en S est-elle résorbée ? ---------------------------------
    cal_before = exp0.marginal_calibration(big_df, {"reb": "pc_reb", "pts": "pc_pts"}, bins=8)
    cal_after = exp0.marginal_calibration(
        big_df, {"reb": "pc_reb_arch", "pts": "pc_pts_arch"}, bins=8)

    lines += [
        "--- Calibration REB : courbe poolée (avant) ---",
        cal_before.query("cat == 'reb'")[["bucket", "n", "p_pred", "p_obs", "gap_pp"]]
            .to_string(index=False),
        "",
        "--- Calibration REB : courbe dédiée 'big' (après) ---",
        "Si le |gap_pp| ne suit plus le même motif systématique bas->haut,",
        "l'élasticité archétype-spécifique a résorbé le biais.",
        cal_after.query("cat == 'reb'")[["bucket", "n", "p_pred", "p_obs", "gap_pp"]]
            .to_string(index=False),
        "",
    ]

    # --- Delta et bootstrap, MÊME population, nouvelle courbe --------------
    rel_mask = ((big_df["p_ind_cond"] >= config.RELEVANT_P_MIN)
                & (big_df["p_ind_cond"] <= config.RELEVANT_P_MAX)).values
    rel = big_df.loc[rel_mask].copy()

    p_ind_old = rel["p_ind_cond"].values
    p_ind_new = exp0.p_dd_independent(rel["pc_pts_arch"], rel["pc_reb_arch"], rel["pc_ast_arch"])
    p_obs = rel["f_dd"].mean()
    delta_old = (p_obs - p_ind_old.mean()) * 100
    delta_new = (p_obs - p_ind_new.mean()) * 100

    lines += [
        f"n matchs (population identique à avant) : {len(rel)}",
        f"p_obs(DD)                                : {p_obs:.4f}",
        f"delta, courbe poolée (référence)         : {delta_old:+.2f} pt",
        f"delta, courbe dédiée 'big'                : {delta_new:+.2f} pt",
        "",
    ]

    rel["p_ind_cond"] = p_ind_new
    boot = exp0.bootstrap_cluster_delta(rel, np.ones(len(rel), dtype=bool), n_boot=2000)
    lo, med, hi = np.percentile(boot, [2.5, 50, 97.5])

    lines += [
        f"Bootstrap (courbe dédiée 'big', 2000 tirages) :",
        f"  médiane = {med:+.2f} pt   IC95% = [{lo:+.2f}, {hi:+.2f}] pt",
        "",
        f"Seuil kill-switch : {config.KILL_SWITCH_DELTA_PP:.2f} pt",
        "",
        "Lecture : si la borne basse de l'IC95% reste nettement au-dessus du",
        "seuil malgré la correction, le signal 'big' est confirmé -- pas un",
        "artefact de courbe minutes mal spécifiée. S'il s'effondre vers ou",
        "sous le seuil, le +3.55pt du run précédent était en bonne partie un",
        "biais de modèle, pas une vraie dépendance résiduelle.",
        "=" * 74,
    ]

    txt = "\n".join(lines)
    print(txt)
    out_path = config.REPORTS_DIR / "exp0_big_refit_report.txt"
    out_path.write_text(txt, encoding="utf-8")
    print(f"\n(rapport écrit dans {out_path})")


if __name__ == "__main__":
    main()
