"""La réallocation bat-elle la baseline seule, sur données réelles ?

Le module `elasticity` v0 avait échoué à cette question — il DÉGRADAIT la
prédiction. Ce rapport pose la même question à sa remplaçante, sur les mêmes
données, avec la même métrique, pour que la comparaison soit honnête.

Découpage volontairement sévère : on regarde d'abord l'ensemble, puis les seuls
matchs où quelqu'un manque, puis ceux où la vacance est importante. Un modèle
qui n'aide que sur l'ensemble, en diluant, ne servirait à rien : c'est
justement sur les grosses absences que les cotes sont censées être mal
calibrées.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.analysis import exp0_dependence as exp0
from ddvalue.minutes import reallocation as RA, rotation


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def assembler(pg: pd.DataFrame, flags: pd.DataFrame, saison: str) -> pd.DataFrame:
    """Effectif de chaque match avec baseline et archétype, sans regard futur."""
    sea = pg[pg["season"] == saison]
    eff = RA.infer_rosters(sea)
    dates = (sea[["game_id", "game_date"]].drop_duplicates()
             .set_index("game_id")["game_date"])
    eff["game_date"] = eff["game_id"].map(dates)

    # Baseline connue AVANT le match : dernière valeur disponible strictement
    # antérieure. merge_asof avec allow_exact_matches=False garantit le « avant ».
    wf = rotation.walk_forward_baseline(pg, saison)
    ref = (wf[["player_id", "game_date", "baseline_minutes"]]
           .sort_values("game_date"))
    eff = eff.sort_values("game_date")
    eff = pd.merge_asof(eff, ref, on="game_date", by="player_id",
                        direction="backward", allow_exact_matches=False)
    eff = eff.rename(columns={"baseline_minutes": "baseline"})
    eff = eff.dropna(subset=["baseline"])

    summ = exp0.player_season_summary(flags[flags["season"] == saison])
    arch = summ.set_index("player_id")["archetype"].to_dict()
    eff["archetype"] = [arch.get(p, "wing") for p in eff["player_id"]]

    reel = sea[["game_id", "player_id", "minutes"]]
    eff = eff.merge(reel, on=["game_id", "player_id"], how="left")
    eff["minutes"] = eff["minutes"].fillna(0.0)

    ref = RA.normal_vacancy(eff)[["game_id", "team_id", "vacance_normale"]]
    return eff.merge(ref, on=["game_id", "team_id"], how="left")


def main() -> None:
    con = db.connect(read_only=True)
    pg = con.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    flags = con.execute(
        "SELECT * FROM player_game_flags WHERE season_type = 'RS'").df()
    con.close()
    if pg.empty:
        raise SystemExit("Base vide — lancer scripts/run_ingest.py d'abord.")
    pg["game_date"] = pd.to_datetime(pg["game_date"])

    saisons = sorted(pg["season"].unique())
    test = config.MINUTES_TEST_SEASON
    it = saisons.index(test)

    L = ["=" * 78, "RÉALLOCATION DES MINUTES APRÈS ABSENCE", "=" * 78, ""]

    # --- calibrage sur la saison précédente --------------------------------
    passe = assembler(pg, flags, saisons[it - 1])
    alpha, beta, mode = RA.fit_alpha_beta(passe)
    L += [f"calibré sur {saisons[it-1]} ({len(passe)} lignes d'effectif)",
          f"  alpha = {alpha:.3f}   (part de l'excès de vacance à ajouter)",
          f"  beta  = {beta:.1f}     (bonus d'affinité d'archétype)",
          f"  mode  = {mode}    (pondération de la répartition)", ""]

    # --- application sur la saison de test ---------------------------------
    eff = assembler(pg, flags, test)
    out = RA.apply_reallocation(eff, alpha, beta, mode)
    joue = out[out["present"]].copy()

    L += [f"évalué sur {test} : {len(joue)} lignes joueur-match jouées", ""]

    L += [f"  vacance brute médiane : {joue['vacance'].median():.1f} min  "
          f"(profondeur normale de rotation)",
          f"  EXCÈS de vacance : médiane {joue['vacance_exces'].median():+.1f}, "
          f"q90 {joue['vacance_exces'].quantile(.9):+.1f}, "
          f"max {joue['vacance_exces'].max():+.1f} min", ""]

    decoupes = [
        ("ensemble du test", joue["vacance_exces"] > -1e9),
        ("excès > 0", joue["vacance_exces"] > 0),
        ("excès >= 10 min", joue["vacance_exces"] >= 10),
        ("excès >= 20 min", joue["vacance_exces"] >= 20),
        ("excès >= 30 min", joue["vacance_exces"] >= 30),
    ]
    L += [f"  {'sous-ensemble':<28}{'n':>7}{'RMSE base':>11}{'RMSE réall.':>13}"
          f"{'gain':>8}{'biais base':>12}"]
    for lab, m in decoupes:
        g = joue[m]
        if len(g) < 100:
            continue
        rb = rmse(g["minutes"], g["baseline"])
        rr = rmse(g["minutes"], g["minutes_realloc"])
        biais = float((g["baseline"] - g["minutes"]).mean())
        L.append(f"  {lab:<28}{len(g):7d}{rb:11.3f}{rr:13.3f}"
                 f"{100*(rb-rr)/rb:7.2f}%{biais:12.2f}")

    # --- le cas de l'auteur : titulaire du même poste absent -------------------
    L += ["", "--- Le cas visé : un titulaire du même archétype manque ---"]
    absents = out[~out["present"]].copy()
    gros = absents[absents["baseline"] >= 26]
    cle = gros.groupby(["game_id", "team_id"])["archetype"].apply(set).to_dict()
    joue["titulaire_meme_poste"] = [
        r["archetype"] in cle.get((r["game_id"], r["team_id"]), set())
        for _, r in joue.iterrows()]
    cible = joue[joue["titulaire_meme_poste"]
                 & (joue["baseline"] >= 12) & (joue["baseline"] <= 30)]
    if len(cible) >= 100:
        rb = rmse(cible["minutes"], cible["baseline"])
        rr = rmse(cible["minutes"], cible["minutes_realloc"])
        L += [f"  n = {len(cible)}",
              f"  minutes réelles moyennes      : {cible['minutes'].mean():.2f}",
              f"  baseline seule                : {cible['baseline'].mean():.2f}"
              f"   (biais {float((cible['baseline']-cible['minutes']).mean()):+.2f})",
              f"  après réallocation            : "
              f"{cible['minutes_realloc'].mean():.2f}"
              f"   (biais {float((cible['minutes_realloc']-cible['minutes']).mean()):+.2f})",
              f"  RMSE : {rb:.3f} -> {rr:.3f}   ({100*(rb-rr)/rb:+.2f} %)",
              "",
              f"  En points de P(DD) (3,94 pt/min) : le biais passe de "
              f"{3.94*abs(float((cible['baseline']-cible['minutes']).mean())):.1f} pt à "
              f"{3.94*abs(float((cible['minutes_realloc']-cible['minutes']).mean())):.1f} pt"]

    # --- où le modèle prédit-il les plus gros bonds ? ----------------------
    joue["bonus"] = joue["minutes_realloc"] - joue["baseline"]
    top = joue.nlargest(15, "bonus")
    noms = pg.drop_duplicates("player_id").set_index("player_id")["player_name"]
    L += ["", "--- Les 15 plus gros bonus prédits, et ce qui s'est passé ---",
          f"  {'joueur':<24}{'base':>7}{'prévu':>8}{'réel':>7}{'erreur':>8}"]
    for _, r in top.iterrows():
        L.append(f"  {str(noms.get(r['player_id'], '?'))[:23]:<24}"
                 f"{r['baseline']:7.1f}{r['minutes_realloc']:8.1f}"
                 f"{r['minutes']:7.1f}{r['minutes_realloc']-r['minutes']:+8.1f}")
    gros_bonus = joue[joue["bonus"] >= 4]
    if len(gros_bonus) >= 50:
        L += ["",
              f"  Sur les {len(gros_bonus)} cas à bonus prévu >= 4 min :",
              f"    baseline seule    : biais "
              f"{float((gros_bonus['baseline']-gros_bonus['minutes']).mean()):+.2f} min, "
              f"RMSE {rmse(gros_bonus['minutes'], gros_bonus['baseline']):.2f}",
              f"    après réallocation: biais "
              f"{float((gros_bonus['minutes_realloc']-gros_bonus['minutes']).mean()):+.2f} min, "
              f"RMSE {rmse(gros_bonus['minutes'], gros_bonus['minutes_realloc']):.2f}"]

    rapport = "\n".join(L) + "\n"
    print(rapport)
    out_path = config.REPORTS_DIR / "reallocation_report.txt"
    out_path.write_text(rapport, encoding="utf-8")
    print(f"(rapport écrit dans {out_path})")


if __name__ == "__main__":
    main()
