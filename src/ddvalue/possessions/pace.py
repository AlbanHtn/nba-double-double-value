"""Pace et possessions, estimés sans jamais regarder le futur."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config


def team_game_index(team_game: pd.DataFrame) -> pd.DataFrame:
    """Rang (0-indexé) de chaque match dans le calendrier de l'équipe, par
    saison — le calendrier D'ÉQUIPE, pas les matchs joués par telle ou telle
    joueuse.

    POURQUOI CETTE DISTINCTION COMPTE. Toute pondération par récence côté
    joueuse (`minutes.rotation`, `rates.player_rates`) qui compte des
    « matchs écoulés » sur la seule séquence des matchs QU'ELLE A JOUÉS ne
    voit jamais un passage à vide : une joueuse qui revient d'une absence de
    3 matchs a son dernier match réel traité comme s'il datait d'hier. Le
    calendrier d'équipe, lui, avance qu'elle ait joué ou non — c'est
    l'horloge de référence pour toute pondération de forme qui doit
    « vieillir » correctement une donnée ancienne, absence comprise.
    """
    tg = (team_game[["team_id", "season", "game_id", "game_date"]]
          .drop_duplicates()
          .sort_values(["team_id", "season", "game_date"]))
    tg["team_game_idx"] = tg.groupby(["team_id", "season"]).cumcount()
    return tg[["team_id", "season", "game_id", "game_date", "team_game_idx"]]


def team_possessions(team_game: pd.DataFrame) -> pd.Series:
    """Possessions d'une équipe sur un match, formule standard.

        poss = FGA − OREB + TOV + 0,44 × FTA

    Le 0,44 approxime la part des lancers francs qui terminent une possession
    (les deux derniers d'une série, pas les techniques ni les and-one).
    """
    return (team_game["fga"] - team_game["oreb"] + team_game["tov"]
            + config.POSS_FTA_COEF * team_game["fta"])


def game_pace(team_game: pd.DataFrame) -> pd.DataFrame:
    """Pace d'un match : possessions ramenées à 48 minutes de jeu.

    Les deux équipes d'un match ont, par construction du basket, presque
    exactement le même nombre de possessions. On moyenne donc les deux
    estimations, ce qui divise par ~racine(2) le bruit de la formule.

    `minutes` en base vaut 240 pour un temps réglementaire (5 joueurs × 48) et
    265 par prolongation ; on divise par 5 pour retrouver la durée du match.
    """
    t = team_game.assign(_poss=team_possessions(team_game))
    g = t.groupby("game_id").agg(
        poss=("_poss", "mean"), team_minutes=("minutes", "mean"),
        season=("season", "first"), game_date=("game_date", "first"))
    duree = (g["team_minutes"] / 5.0).clip(lower=1.0)
    g["pace"] = 48.0 * g["poss"] / duree
    return g.reset_index()


def _k_shrinkage(team_game: pd.DataFrame, seasons_avant: list[str]) -> float:
    """Nombre de matchs à partir duquel on croit autant l'équipe que la ligue.

        w = n / (n + K)      avec   K = variance_intra / variance_inter

    K est le rapport entre le bruit d'un match et la vraie dispersion des
    identités d'équipe. Une ligue où toutes les équipes jouent au même rythme a
    une variance inter nulle, donc K infini, donc aucun crédit accordé à la
    moyenne d'équipe : exactement le comportement voulu.

    Estimé sur les saisons ANTÉRIEURES. Les estimer sur la saison en cours
    ferait entrer le futur dans le poids appliqué aux premiers matchs — fuite
    mesurée à 9,93 unités de pace avant correction, débusquée par
    `test_possessions_synthetic.py`.
    """
    ref = team_game[team_game["season"].isin(seasons_avant)]
    if ref.empty:
        return float(config.PACE_PRIOR_GAMES)
    gp = game_pace(ref)
    t = ref[["game_id", "team_id", "season"]].merge(
        gp[["game_id", "pace"]], on="game_id")
    moyennes = t.groupby(["season", "team_id"])["pace"].mean()
    var_inter = float(moyennes.groupby("season").var(ddof=1).mean())
    var_intra = float(t.groupby(["season", "team_id"])["pace"].var(ddof=1).mean())
    n_moy = float(t.groupby(["season", "team_id"]).size().mean())
    # La variance observée des moyennes d'équipe contient déjà le bruit
    # d'échantillonnage : on le retranche pour isoler la vraie dispersion.
    tau2 = max(var_inter - var_intra / max(n_moy, 1.0), 1e-6)
    return float(np.clip(var_intra / tau2, 1.0, 500.0))


def walk_forward_pace(team_game: pd.DataFrame, test_season: str) -> pd.DataFrame:
    """Pace attendu de chaque match de `test_season`, connu avant le coup d'envoi.

    Forme multiplicative classique, qui traite le pace d'un match comme la
    rencontre de deux tendances :

        pace_attendu = pace_équipe × pace_adversaire / pace_ligue

    Une équipe rapide contre une équipe lente donne un match moyen ; deux
    équipes rapides s'additionnent. Une simple moyenne des deux ne produirait
    pas cet effet.

    Les trois termes sont estimés en expansion sur les matchs déjà joués de la
    saison, décalés d'un match (`shift(1)`) : le match courant n'entre jamais
    dans sa propre prédiction.

    **Shrinkage indispensable ici.** La tendance de pace d'une équipe est un
    signal faible — sur données réelles, le modèle multiplicatif ne gagne que
    9 % de RMSE sur la moyenne de ligue (4,54 contre 4,97, pour un écart-type
    de 4,96). Sans régularisation, on prendrait le bruit des premiers matchs
    pour une identité de jeu. Le poids est empirique bayésien : la variance
    vraie entre équipes est estimée par méthode des moments, comme pour les
    bumps du module minutes. Aucun hyperparamètre à régler.
    """
    gp = game_pace(team_game)
    t = team_game[["game_id", "team_id", "season", "game_date"]].merge(
        gp[["game_id", "pace"]], on="game_id")
    t = t[t["season"] == test_season].sort_values(["team_id", "game_date"]).copy()
    if t.empty:
        return t.assign(pace_prevu=[], pace_ligue=[])

    # --- moyenne de ligue en expansion, décalée -----------------------------
    t = t.sort_values("game_date")
    lg = t["pace"].expanding().mean().shift(1)
    t["pace_ligue"] = lg.bfill()

    # --- moyenne par équipe en expansion, décalée ---------------------------
    t = t.sort_values(["team_id", "game_date"])
    grp = t.groupby("team_id", sort=False)["pace"]
    t["team_moy"] = grp.transform(lambda s: s.shift(1).expanding().mean())
    t["team_n"] = grp.cumcount()

    # --- shrinkage vers la moyenne de ligue ---------------------------------
    saisons = sorted(team_game["season"].unique())
    avant = saisons[:saisons.index(test_season)] if test_season in saisons else []
    k = _k_shrinkage(team_game, avant)
    n = t["team_n"].to_numpy(dtype=float)
    w = n / (n + k)

    team_moy = t["team_moy"].fillna(t["pace_ligue"]).to_numpy()
    ligue = t["pace_ligue"].to_numpy()
    t["team_rating"] = ligue + w * (team_moy - ligue)
    t["shrink_k"] = k

    # --- adversaire ---------------------------------------------------------
    adv = t[["game_id", "team_id", "team_rating"]].rename(
        columns={"team_id": "opp_id", "team_rating": "opp_rating"})
    m = t.merge(adv, on="game_id")
    m = m[m["team_id"] != m["opp_id"]].copy()
    m["pace_prevu"] = (m["team_rating"] * m["opp_rating"]
                       / m["pace_ligue"].clip(lower=1e-6))
    m.attrs["shrink_k"] = k
    return m[["game_id", "team_id", "season", "game_date", "pace",
              "pace_ligue", "team_rating", "opp_rating", "pace_prevu",
              "shrink_k"]]


def predict_pregame_pace(team_game: pd.DataFrame, date: pd.Timestamp, season: str,
                         matchups: list[tuple[int, int]]) -> pd.DataFrame:
    """Pace attendu pour des matchs qui n'ont pas encore de box score.

    Même formule que `walk_forward_pace` (rating d'équipe = moyenne de ligue
    en expansion + shrinkage vers la moyenne d'équipe), évaluée une fois sur
    tout le passé disponible plutôt que ligne par ligne avec `shift(1)` — il
    n'y a qu'un seul point à prédire, pas une saison de matchs déjà joués à
    rejouer.

    `matchups` : liste de `(team_id, opp_team_id)` pour la soirée.
    """
    hist = team_game[team_game["game_date"] < pd.Timestamp(date)]
    gp = game_pace(hist)
    t = hist[["game_id", "team_id", "season"]].merge(
        gp[["game_id", "pace"]], on="game_id")

    saisons = sorted(team_game["season"].unique())
    avant = saisons[:saisons.index(season)] if season in saisons else saisons
    k = _k_shrinkage(team_game, avant)

    cur = t[t["season"] == season]
    pace_ligue = float(cur["pace"].mean()) if len(cur) else float(t["pace"].mean())
    team_moy = cur.groupby("team_id")["pace"].mean()
    team_n = cur.groupby("team_id").size()

    rows = []
    for tid, opp in matchups:
        def rating(team_id):
            n = float(team_n.get(team_id, 0))
            w = n / (n + k)
            moy = float(team_moy.get(team_id, pace_ligue))
            return pace_ligue + w * (moy - pace_ligue)

        r_team, r_opp = rating(tid), rating(opp)
        rows.append({"team_id": tid, "opp_team_id": opp, "season": season,
                    "pace_ligue": pace_ligue, "team_rating": r_team,
                    "opp_rating": r_opp,
                    "pace_prevu": r_team * r_opp / max(pace_ligue, 1e-6),
                    "shrink_k": k})
    return pd.DataFrame(rows)


def player_possessions(minutes: np.ndarray, sigma_minutes: np.ndarray,
                       pace: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Possessions offensives d'un joueur, moyenne et écart-type.

        possessions = pace × minutes / 48

    Le pace prévu étant traité comme connu (son incertitude pèse 1 % de la
    variance totale, cf. le docstring du module), la transformation est un
    simple facteur d'échelle : l'écart-type se transporte tel quel.

    Rendre l'incertitude du pace serait faisable mais reviendrait à ajouter du
    bruit de second ordre à une quantité dominée par les minutes.
    """
    f = np.asarray(pace, dtype=float) / 48.0
    return np.asarray(minutes, dtype=float) * f, np.asarray(sigma_minutes, dtype=float) * f
