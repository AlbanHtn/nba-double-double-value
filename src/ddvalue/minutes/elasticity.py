"""Élasticité de remplacement : de combien les minutes d'un joueur B montent
quand un coéquipier précis A est absent.

C'est la pièce qui porte l'alpha de toute la thèse : un intérieur qui prend
un surcroît de jeu voit ses points ET ses rebonds grimper ensemble, parce que
c'est structurellement une plus grosse soirée pour lui — pas juste plus de
tentatives. Savoir PRÉVOIR ce surcroît avant le marché est le seul canal
d'exécution qui ne dépend pas de la fraîcheur de l'information (la thèse
structurelle, pas la thèse informationnelle qu'on avait mise de côté).

Estimé uniquement à partir des box scores déjà ingérés. Aucune archive
d'infirmerie n'est nécessaire ICI — seulement pour l'inférence en temps réel,
plus tard. L'absence est proxée par : le joueur n'a aucune ligne dans
player_game pour ce game_id, quelle qu'en soit la cause (blessure, repos,
DNP-coach, trade). C'est une simplification assumée : on ne distingue pas la
cause historiquement, alors qu'à l'inférence on la connaîtra (rapport
d'absence). Le signal mesuré ici (redistribution moyenne, cause confondue)
est un point de départ à affiner, pas la version finale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config


def _presence_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Matrice game_id x player_id, 1 si minutes>0 ce match, 0 sinon
    (structurellement absent, via fill_value — pas juste une valeur nulle)."""
    return df.assign(played=(df["minutes"] > 0).astype(int)).pivot_table(
        index="game_id", columns="player_id", values="played",
        fill_value=0, aggfunc="max",
    )


def _minutes_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(
        index="game_id", columns="player_id", values="minutes",
        fill_value=0.0, aggfunc="max",
    )


def compute_bumps(df: pd.DataFrame, min_games: int | None = None,
                  n_boot: int = 400, seed: int = 7,
                  block: int | None = None) -> pd.DataFrame:
    """Pour chaque paire (B, A) sur la même équipe ET la même saison :

        bump(B|A) = minutes moyennes de B quand A est absent
                    − minutes moyennes de B quand A joue

    Le regroupement inclut impérativement `season`. `team_id` est stable d'une
    saison à l'autre chez nba_api, les rosters non : regroupé par `team_id`
    seul, un joueur transféré se lit comme « absent toute la saison » et
    n'importe quelle tendance de saison sans rapport (nouvel entraîneur,
    montée en rôle) se fait passer pour un effet de remplacement. C'était le
    bug 1 ; couvert par `scenario_no_spurious_rival_across_seasons` dans
    scripts/test_minutes_synthetic.py.

    Ne conserve que les paires avec au moins `min_games` matchs dans CHACUN
    des deux groupes — sous ce seuil, une différence de moyennes est trop
    bruitée pour être exploitable.

    Ajoute un IC95% bootstrap (rééchantillonnage des matchs dans chaque
    groupe) sur le bump : indispensable, car un simple argmax sur le point
    estimé attribue toujours un "rival" à tout le monde, même aux joueurs
    sans relation de remplacement réelle — cf. test_minutes_synthetic.py, où
    les joueurs de contrôle sans vrai rival se voyaient assigner un bump
    fantôme de bruit avant l'ajout de ce filtre.
    """
    min_games = min_games if min_games is not None else config.MIN_GAMES_FOR_BUMP
    block = config.MINUTES_BOOT_BLOCK_GAMES if block is None else block
    block = max(1, int(block))
    rng = np.random.default_rng(seed)
    rows = []

    for (team_id, season), g in df.groupby(["team_id", "season"]):
        # Ordre chronologique réel : le bootstrap par blocs n'a de sens que sur
        # une séquence de matchs, pas sur un ensemble non ordonné.
        order = (g[["game_id", "game_date"]].drop_duplicates()
                 .sort_values("game_date")["game_id"].tolist())
        pres = _presence_matrix(g).reindex(order, fill_value=0)
        mins = _minutes_matrix(g).reindex(order, fill_value=0.0)
        players = pres.columns.tolist()
        n_games = len(order)
        if len(players) < 2 or n_games < 2 * min_games:
            continue

        boot_idx = _block_bootstrap_indices(n_games, block, n_boot, rng)
        P = pres.to_numpy()
        M = mins.to_numpy()

        for ai, a in enumerate(players):
            games_a_out = P[:, ai] == 0
            games_a_in = ~games_a_out
            if games_a_out.sum() < min_games or games_a_in.sum() < min_games:
                continue

            for bi, b in enumerate(players):
                if b == a:
                    continue
                played = M[:, bi] > 0          # B doit avoir vraiment joué
                sel_out = games_a_out & played
                sel_in = games_a_in & played
                if sel_out.sum() < min_games or sel_in.sum() < min_games:
                    continue

                bump = float(M[sel_out, bi].mean() - M[sel_in, bi].mean())
                lo, hi = _boot_ci(M[:, bi], sel_out, sel_in, boot_idx)

                rows.append({
                    "team_id": team_id, "season": season, "player_b": b, "player_a": a,
                    "n_a_out": int(sel_out.sum()), "n_a_in": int(sel_in.sum()),
                    "bump_minutes": bump, "bump_ci_lo": lo, "bump_ci_hi": hi,
                })

    return pd.DataFrame(rows)


def _block_bootstrap_indices(n_games: int, block: int, n_boot: int,
                             rng: np.random.Generator) -> np.ndarray:
    """Bootstrap par blocs mobiles sur la séquence de matchs.

    Rééchantillonner les matchs un par un suppose qu'ils sont indépendants. Ils
    ne le sont pas : mesuré sur 2024-25, une série d'absences dure en moyenne
    **9,3 matchs consécutifs contre 3,3 si les absences étaient indépendantes**
    (facteur 2,85), et 30 % des joueurs voient leurs minutes moyennes bouger de
    plus de 4 minutes entre la première et la seconde moitié de saison.

    Conséquence : comparer « les matchs où A était absent » à « les autres »,
    c'est comparer deux PÉRIODES, pas deux échantillons interchangeables. Une
    partie du bump mesuré n'est que la dérive de rôle de B pendant ce bloc. Un
    bootstrap i.i.d. ne voit rien de tout ça et produit des IC trop étroits, ce
    qui fait ensuite croire à une précision qui n'existe pas.

    Le bootstrap par blocs tire des tronçons consécutifs de `block` matchs, ce
    qui conserve la dépendance temporelle locale et élargit l'IC de la juste
    quantité.
    """
    n_blocks = int(np.ceil(n_games / block))
    starts = rng.integers(0, max(1, n_games - block + 1),
                          size=(n_boot, n_blocks))
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)
    return np.minimum(idx[:, :n_games], n_games - 1)


def _boot_ci(minutes_b: np.ndarray, sel_out: np.ndarray, sel_in: np.ndarray,
             boot_idx: np.ndarray) -> tuple[float, float]:
    """IC95% du bump sur les séquences rééchantillonnées par blocs."""
    mb = minutes_b[boot_idx]                      # (n_boot, n_games)
    out = sel_out[boot_idx]
    inn = sel_in[boot_idx]
    n_out = out.sum(axis=1)
    n_in = inn.sum(axis=1)
    ok = (n_out > 0) & (n_in > 0)
    if not ok.any():
        return float("nan"), float("nan")
    m_out = np.where(n_out > 0, (mb * out).sum(axis=1) / np.maximum(n_out, 1), np.nan)
    m_in = np.where(n_in > 0, (mb * inn).sum(axis=1) / np.maximum(n_in, 1), np.nan)
    boot = (m_out - m_in)[ok]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def shrink_bumps(bumps: pd.DataFrame, mu: float | None = None) -> pd.DataFrame:
    """Shrinkage empirique bayésien de chaque bump vers la moyenne de population.

    POURQUOI. Un bump brut est une différence de deux moyennes sur peu de
    matchs. Prendre ensuite, pour chaque joueur, le coéquipier au bump le plus
    élevé revient à sélectionner l'erreur de mesure la plus favorable : c'est
    la malédiction du vainqueur. Mesuré sur les vraies données — les bumps
    ainsi retenus valaient +8,20 min sur la saison d'estimation et +2,62 min
    pour les MÊMES paires la saison suivante, contre un témoin non filtré
    stable à +1,09 -> +1,43.

    Filtrer sur l'IC ne protège pas : l'IC est calculé sur les matchs qui ont
    servi à choisir. Le filtre EST la sélection.

    COMMENT. On traite les bumps comme des tirages autour d'une moyenne de
    ligue, chacun mesuré avec sa propre imprécision :

        b_i ~ N(theta_i, se_i^2)     theta_i ~ N(mu, tau^2)
        b_shrunk_i = mu + w_i * (b_i - mu)      w_i = tau^2 / (tau^2 + se_i^2)

    Un bump estimé sur beaucoup de matchs (se petit) est peu déplacé ; un bump
    estimé sur huit matchs est largement ramené vers la moyenne. C'est
    exactement le comportement voulu : ce sont les seconds qui produisaient les
    faux rivaux.

    `mu` et `tau^2` sont estimés sur l'ENSEMBLE des paires estimables — donc
    avant toute sélection, sinon on ré-introduit le biais qu'on corrige.
    tau^2 par méthode des moments : Var(b) = tau^2 + moyenne(se^2). Aucun
    hyperparamètre à régler, rien à optimiser par recherche sur grille.

    `se_i` est déduit de l'IC95% bootstrap déjà calculé par `compute_bumps`.
    Un IC dégénéré (n_boot=1, largeur nulle) donne w=1, c'est-à-dire aucun
    shrinkage — cohérent, mais à ne pas utiliser en production.
    """
    if bumps.empty:
        return bumps.assign(bump_se=[], bump_shrunk=[])

    out = bumps.copy()
    # 1.959964 = quantile normal à 97,5 % ; l'IC bootstrap est à 95 %.
    se = (out["bump_ci_hi"] - out["bump_ci_lo"]) / (2.0 * 1.959964)
    se = se.clip(lower=0.0)

    mu = float(out["bump_minutes"].mean()) if mu is None else float(mu)
    var_obs = float(out["bump_minutes"].var(ddof=1)) if len(out) > 1 else 0.0
    tau2 = max(0.0, var_obs - float((se ** 2).mean()))

    denom = tau2 + se ** 2
    w = np.where(denom > 0, tau2 / denom.where(denom > 0, 1.0), 1.0)

    out["bump_se"] = se
    out["bump_shrink_w"] = w
    out["bump_shrunk"] = mu + w * (out["bump_minutes"] - mu)
    out.attrs["shrink_mu"] = mu
    out.attrs["shrink_tau2"] = tau2
    return out


def restrict_to_roster(rivals: pd.DataFrame, games: pd.DataFrame,
                       season: str) -> pd.DataFrame:
    """Ne garde que les rivaux encore présents dans l'effectif à `season`.

    Corrige le bug 3. L'absence est proxée par « aucune ligne dans
    player_game » : un rival parti dans une autre équipe entre la saison
    d'estimation et la saison d'application est donc lu comme absent à CHAQUE
    match, et son bump s'applique partout.

    Mesuré sur les vraies données : 119 des 269 rivaux appris en 2024-25
    (44 %) n'étaient plus dans l'effectif en 2025-26, et pour ceux-là
    l'ajustement se déclenchait 93 % du temps.

    À l'inférence réelle, ce filtre sera remplacé par le rapport d'absence
    officiel, qui distingue « absent ce soir » de « ne fait plus partie de
    l'équipe ». Ici on ne dispose que des box scores.
    """
    if rivals.empty:
        return rivals
    roster = games[games["season"] == season].groupby("team_id")["player_id"].apply(set)
    keep = [
        r["player_a"] in roster.get(r["team_id"], set())
        for _, r in rivals.iterrows()
    ]
    return rivals[pd.Series(keep, index=rivals.index)].reset_index(drop=True)


def primary_rival(bumps: pd.DataFrame, min_bump_ci_lo: float | None = None,
                  value_col: str = "bump_minutes",
                  min_value: float | None = None) -> pd.DataFrame:
    """Pour chaque (team_id, season, player_b), le coéquipier A associé à la
    plus grande valeur de `value_col`, parmi les candidats retenus.

    Un joueur sans candidat n'apparaît simplement pas dans la sortie — c'est le
    comportement voulu : pas de rival détecté, pas d'ajustement, retour à la
    baseline seule.

    Deux façons de filtrer, à ne PAS cumuler :

    - `min_bump_ci_lo` — filtre historique sur la borne basse de l'IC95%.
      Conservé pour les diagnostics, mais il ne corrige pas les comparaisons
      multiples : l'IC est calculé sur les matchs qui ont servi à choisir, donc
      le filtre est lui-même la sélection. Ne pas l'utiliser seul.
    - `min_value` sur `value_col="bump_shrunk"` — voie recommandée. Le
      shrinkage (cf. `shrink_bumps`) a déjà absorbé le bruit d'estimation ; il
      ne reste qu'à écarter les ajustements trop petits pour changer une
      décision. Empiler le filtre d'IC par-dessus reviendrait à compter deux
      fois la même correction, en plus conservateur d'un côté et en biaisé de
      l'autre.

    Simplification v0 : un seul rival par joueur, pas une somme pondérée sur
    plusieurs coéquipiers absents simultanément. C'est cette sélection par
    maximum qui porte le biais résiduel ; la somme pondérée la supprimerait.
    """
    if bumps.empty:
        return bumps
    sig = bumps
    if min_bump_ci_lo is not None:
        sig = sig[sig["bump_ci_lo"] > min_bump_ci_lo]
    if min_value is not None:
        sig = sig[sig[value_col] >= min_value]
    if sig.empty:
        return sig
    idx = sig.groupby(["team_id", "season", "player_b"])[value_col].idxmax()
    return sig.loc[idx].reset_index(drop=True)
