"""Backtest du mécanisme d'élasticité de remplacement sur les vraies données.

Entraîne (baseline + élasticité) sur la seule saison `MINUTES_FIT_SEASON`,
teste sur `MINUTES_TEST_SEASON` tenue à l'écart — aucune fuite temporelle, et
aucune clé de lookup ambiguë (cf. HANDOFF, bug 2). Compare la prédiction des minutes
avec vs sans l'ajustement d'élasticité, sur l'ensemble du test ET
spécifiquement sur les matchs où le rival principal détecté était absent
(c'est là, et seulement là, que l'ajustement doit faire une différence).

Un joueur qui a changé d'équipe entre les saisons d'entraînement et la saison
de test n'a pas de baseline exploitable pour sa nouvelle équipe — exclu du
backtest, compté séparément.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.minutes import elasticity, rotation


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def _assert_unique(df: pd.DataFrame, keys: list[str], label: str) -> None:
    """Garde-fou contre le retour du bug 2.

    `set_index(...).to_dict()` / `.loc` sur une clé dupliquée ne lève rien :
    la dernière ligne écrase silencieusement les précédentes. Comme
    l'entraînement ne porte que sur une saison, ces clés DOIVENT être uniques ;
    si quelqu'un repoole des saisons un jour, on veut un crash, pas un
    résultat faux.
    """
    n_dup = len(df) - df.groupby(keys).ngroups
    if n_dup:
        raise SystemExit(
            f"{n_dup} clé(s) {tuple(keys)} dupliquée(s) dans '{label}' — "
            "l'entraînement porte-t-il bien sur une seule saison "
            f"(config.MINUTES_FIT_SEASON) ? Voir HANDOFF, bug 2."
        )


def main() -> None:
    con = db.connect(read_only=True)
    all_games = con.execute(
        "SELECT * FROM player_game WHERE season_type = 'RS'"
    ).df()
    con.close()
    if all_games.empty:
        raise SystemExit("Base vide — lancer scripts/run_ingest.py d'abord.")

    train = all_games[all_games["season"] == config.MINUTES_FIT_SEASON].copy()
    test = all_games[all_games["season"] == config.MINUTES_TEST_SEASON].copy()
    print(f"train ({config.MINUTES_FIT_SEASON}) : {len(train)} lignes")
    print(f"test  ({config.MINUTES_TEST_SEASON}) : {len(test)} lignes")

    # --- Baseline glissante : une valeur par match, sans aucun futur -------
    wf = rotation.walk_forward_baseline(all_games, config.MINUTES_TEST_SEASON)
    prior_levels = rotation.dispersion_prior_by_level(
        all_games, config.MINUTES_TEST_SEASON)
    wf = rotation.walk_forward_dispersion(wf, prior_levels)
    _assert_unique(wf, ["player_id", "game_id"], "baseline glissante")
    base_lookup = wf.set_index(["player_id", "game_id"])["baseline_minutes"].to_dict()
    sigma_lookup = wf.set_index(["player_id", "game_id"])["sigma_minutes"].to_dict()
    n_joues = int((test["minutes"] > 0).sum())
    print(f"\nbaseline glissante : {len(wf)} matchs couverts sur {n_joues} joués "
          f"({100*len(wf)/max(n_joues,1):.0f} %)")
    print(f"  dont sans prior de saison précédente (rookies/arrivants) : "
          f"{int((~wf['has_prior']).sum())} matchs, "
          f"{wf.loc[~wf['has_prior'], 'player_id'].nunique()} joueurs")

    bumps = elasticity.compute_bumps(train)
    print(f"{len(bumps)} paires estimables (min_games={config.MIN_GAMES_FOR_BUMP}, "
          f"bootstrap par blocs de {config.MINUTES_BOOT_BLOCK_GAMES} matchs)")

    if config.MINUTES_SHRINK_ENABLED:
        bumps = elasticity.shrink_bumps(bumps)
        print(f"shrinkage : mu={bumps.attrs['shrink_mu']:+.2f} min, "
              f"tau={np.sqrt(bumps.attrs['shrink_tau2']):.2f} min, "
              f"poids médian={bumps['bump_shrink_w'].median():.3f}")
        bump_col = "bump_shrunk"
        rivals = elasticity.primary_rival(
            bumps, value_col=bump_col,
            min_value=config.MIN_BUMP_SHRUNK_MINUTES)
        print(f"{len(rivals)} joueurs avec un rival retenu "
              f"(bump après shrinkage >= {config.MIN_BUMP_SHRUNK_MINUTES} min)")
    else:
        bump_col = "bump_minutes"
        rivals = elasticity.primary_rival(
            bumps, min_bump_ci_lo=config.MIN_BUMP_CI_LO_MINUTES)
        print(f"{len(rivals)} joueurs avec un rival principal significatif "
              f"(IC95% du bump > {config.MIN_BUMP_CI_LO_MINUTES} min)")

    # Bug 3 : un rival parti dans une autre équipe est lu comme absent à chaque
    # match de la saison de test, et son bump s'appliquerait partout.
    n_avant = len(rivals)
    rivals = elasticity.restrict_to_roster(rivals, all_games, config.MINUTES_TEST_SEASON)
    print(f"{n_avant - len(rivals)} rivaux écartés car absents de l'effectif "
          f"{config.MINUTES_TEST_SEASON} -> {len(rivals)} conservés")

    _assert_unique(rivals, ["team_id", "player_b"], "rivaux")
    rival_lookup = rivals.set_index(["team_id", "player_b"])[["player_a", bump_col]]

    # Présence des rivaux calculée sur train+test : à l'inférence réelle, ce
    # sera le rapport d'absence du soir : ici on utilise directement le box
    # score du match de test, ce qui est légitime pour ÉVALUER le mécanisme
    # (on connaît déjà qui a joué), pas pour le déployer en production.
    pres_all = elasticity._presence_matrix(all_games)

    # --- Construire les prédictions sur le test -----------------------------
    rows = []
    n_no_baseline = 0
    for _, r in test[test["minutes"] > 0].iterrows():
        key = (r["player_id"], r["game_id"])
        if key not in base_lookup:
            n_no_baseline += 1
            continue
        baseline = base_lookup[key]
        pred_naive = baseline
        pred_elastic = baseline
        rival_out = False

        rkey = (r["team_id"], r["player_id"])
        if rkey in rival_lookup.index:
            a, bump = rival_lookup.loc[rkey, ["player_a", bump_col]]
            if r["game_id"] in pres_all.index and a in pres_all.columns:
                if pres_all.loc[r["game_id"], a] == 0:
                    pred_elastic = baseline + bump
                    rival_out = True

        rows.append({
            "player_id": r["player_id"], "game_id": r["game_id"],
            "minutes_reel": r["minutes"], "pred_naive": pred_naive,
            "pred_elastic": pred_elastic, "rival_out": rival_out,
            "sigma": sigma_lookup[key],
        })

    ev = pd.DataFrame(rows)
    print(f"\nn évaluable = {len(ev)}  (exclus, pas de baseline train : {n_no_baseline})")
    print(f"dont matchs à rival détecté absent = {int(ev['rival_out'].sum())}")

    sortie = "élastique" if config.MINUTES_APPLY_ELASTICITY else "naïf"
    print(f"\n>>> Sortie officielle du module (config.MINUTES_APPLY_ELASTICITY="
          f"{config.MINUTES_APPLY_ELASTICITY}) : {sortie}")
    print("    Les deux colonnes restent mesurées ci-dessous pour suivre "
          "l'écart.")

    print("\n--- Ensemble du test ---")
    print(f"naïf     : RMSE={rmse(ev.minutes_reel, ev.pred_naive):.2f}"
          f"   MAE={mae(ev.minutes_reel, ev.pred_naive):.2f}")
    print(f"élastique: RMSE={rmse(ev.minutes_reel, ev.pred_elastic):.2f}"
          f"   MAE={mae(ev.minutes_reel, ev.pred_elastic):.2f}")

    sub = ev[ev["rival_out"]]
    print(f"\n--- Matchs à rival détecté absent (n={len(sub)}) ---")
    if len(sub) >= 30:
        print(f"naïf     : RMSE={rmse(sub.minutes_reel, sub.pred_naive):.2f}"
              f"   MAE={mae(sub.minutes_reel, sub.pred_naive):.2f}")
        print(f"élastique: RMSE={rmse(sub.minutes_reel, sub.pred_elastic):.2f}"
              f"   MAE={mae(sub.minutes_reel, sub.pred_elastic):.2f}")
    else:
        print(f"Échantillon trop petit (n={len(sub)}) pour conclure sereinement.")

    # --- Calibration de la distribution --------------------------------------
    # C'est le critère qui compte pour la suite du pipeline, davantage que le
    # RMSE : ce que `possessions` puis `rates` consomment, c'est une
    # distribution de minutes. Une distribution trop étroite fabriquerait des
    # queues trop fines, et les queues sont exactement ce qui se joue sur un
    # seuil à 10.
    z = (ev.minutes_reel - ev.pred_naive).abs() / ev.sigma
    print("\n--- Calibration de l'incertitude (baseline naïve) ---")
    print(f"sigma médian = {ev.sigma.median():.2f} min")
    print("intervalle | couverture réelle")
    for q, zq in [(0.50, 0.6745), (0.80, 1.2816), (0.95, 1.9600)]:
        print(f"    {100*q:5.0f} % |      {100*float((z <= zq).mean()):5.1f} %")

    # --- Sauvegarde ----------------------------------------------------------
    out_dir = config.REPORTS_DIR
    rivals.to_csv(out_dir / "minutes_rivals.csv", index=False)
    ev.to_csv(out_dir / "minutes_backtest_eval.csv", index=False)
    print(f"\n(détail écrit dans {out_dir})")


if __name__ == "__main__":
    main()
