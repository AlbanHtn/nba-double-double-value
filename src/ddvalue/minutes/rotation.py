"""Baseline de rotation : la part de minutes 'normale' d'un joueur en pleine
santé de l'effectif.

Volontairement simple pour cette première brique testable : moyenne pondérée
par récence (poids exponentiel en nombre de matchs, pas en jours calendaires
— les matchs ne sont pas espacés régulièrement et les back-to-back
fausseraient une pondération par jours). Le shrinkage vers un a priori
d'archétype et la modélisation de la dispersion viendront une fois
l'élasticité de remplacement validée.
"""

from __future__ import annotations

import bisect

import numpy as np
import pandas as pd

from .. import config, recency as RC
from ..possessions import pace as PACE


def baseline_minutes(df: pd.DataFrame, half_life_games: int | None = None) -> pd.DataFrame:
    """Une ligne par (player_id, team_id, season) : baseline pondérée par
    récence sur les matchs joués (minutes > 0).

    Le poids du match le plus ancien de la fenêtre décroît de moitié tous les
    `half_life_games` matchs plus récents.
    """
    half_life_games = (config.MINUTES_HALF_LIFE_GAMES if half_life_games is None
                       else half_life_games)
    d = df[df["minutes"] > 0].copy()
    out = []
    for (pid, tid, season), g in d.groupby(["player_id", "team_id", "season"]):
        g = g.sort_values("game_date")
        n = len(g)
        games_ago = (n - 1) - np.arange(n)  # 0 = match le plus récent
        w = 0.5 ** (games_ago / max(half_life_games, 1))
        base = float(np.average(g["minutes"].values, weights=w))
        out.append({
            "player_id": pid, "team_id": tid, "season": season,
            "baseline_minutes": base, "n_games": n,
        })
    return pd.DataFrame(out)


def _season_prior_map(games: pd.DataFrame, test_season: str,
                      half_life_games: int) -> tuple[dict[str, float], float]:
    """Prior par joueur (baseline de la saison précédente, toutes équipes) et
    prior de ligue (moyenne des saisons antérieures). Factorisé ici parce que
    `walk_forward_baseline` (backtest, une ligne par match déjà joué) et
    `predict_pregame_baseline` (production, un point à l'instant présent) ont
    besoin exactement du même calcul."""
    seasons = sorted(games["season"].unique())
    # `test_season` peut n'avoir encore aucun match (soirée d'ouverture).
    idx = bisect.bisect_left(seasons, test_season)
    prior_map: dict[str, float] = {}
    if idx > 0:
        prev = games[games["season"] == seasons[idx - 1]]
        pb = baseline_minutes(prev, half_life_games)
        w_games = pb["n_games"].clip(lower=1)
        prior_map = (pb.assign(wm=pb["baseline_minutes"] * w_games)
                     .groupby("player_id")
                     .apply(lambda x: float(x["wm"].sum() / x["n_games"].clip(lower=1).sum()),
                            include_groups=False)
                     .to_dict())
    played = games["minutes"] > 0
    passe = games[games["season"].isin(seasons[:idx]) & played]
    league_prior = float(passe["minutes"].mean()) if len(passe) else \
        float(games.loc[played, "minutes"].mean())
    return prior_map, league_prior


def _team_game_targets(team_games: pd.DataFrame, roster: pd.DataFrame,
                       season: str) -> pd.DataFrame:
    """Pour chaque équipe du `roster`, le `team_game_idx` du PROCHAIN match
    (dernier match d'équipe connu cette saison + 1, ou 0 en tout début de
    saison) — la cible sur laquelle caler la pondération de récence."""
    tgi = PACE.team_game_index(team_games)
    tgi = tgi[tgi["season"] == season]
    next_idx = tgi.groupby("team_id")["team_game_idx"].max().add(1)
    out = roster[["player_id", "team_id"]].drop_duplicates("player_id").copy()
    out["team_game_idx"] = out["team_id"].map(next_idx).fillna(0.0)
    return out


def predict_pregame_baseline(games: pd.DataFrame, team_games: pd.DataFrame,
                             date: pd.Timestamp, season: str, roster: pd.DataFrame,
                             half_life_short: float | None = None,
                             half_life_long: float | None = None,
                             w_short: float | None = None,
                             prior_weight_games: float | None = None
                             ) -> pd.DataFrame:
    """Baseline de minutes pour un match qui n'a PAS encore de box score,
    pondérée par récence sur l'horloge du calendrier D'ÉQUIPE (`recency.py`).

    Contrairement à `walk_forward_baseline` (récence sur les matchs JOUÉS par
    la joueuse), une absence de plusieurs matchs vieillit correctement les
    données d'avant l'absence : ce n'est plus « son dernier match joué »
    qu'on regarde, mais « depuis combien de matchs d'ÉQUIPE ce chiffre
    date-t-il ».

    `roster` : DataFrame `player_id, team_id` pour CE soir — l'équipe vient du
    roster, pas de l'historique (une joueuse tout juste signée n'a pas encore
    de ligne cette saison). Une ligne en sortie par joueuse du roster, même
    sans le moindre match joué cette saison (retombe alors intégralement sur
    le prior).
    """
    half_life_short = config.FORM_HALF_LIFE_SHORT if half_life_short is None else half_life_short
    half_life_long = config.FORM_HALF_LIFE_LONG if half_life_long is None else half_life_long
    w_short = config.FORM_SHORT_WEIGHT if w_short is None else w_short
    prior_weight_games = (config.FORM_PRIOR_WEIGHT_GAMES
                          if prior_weight_games is None else prior_weight_games)

    hist = games[games["game_date"] < pd.Timestamp(date)]
    prior_map, league_prior = _season_prior_map(hist, season, config.MINUTES_HALF_LIFE_GAMES)

    roster = roster[["player_id", "team_id"]].drop_duplicates("player_id").copy()
    cibles = _team_game_targets(team_games, roster, season)

    tgi = PACE.team_game_index(team_games)
    played = (hist[(hist["minutes"] > 0) & (hist["season"] == season)]
             .merge(tgi[["team_id", "season", "game_id", "team_game_idx"]],
                    on=["team_id", "season", "game_id"], how="inner"))
    played["_grp"] = played["player_id"].astype(str) + "_" + played["team_id"].astype(str)
    cibles["_grp"] = cibles["player_id"].astype(str) + "_" + cibles["team_id"].astype(str)

    synth = cibles[["_grp", "player_id", "team_id", "team_game_idx"]].assign(minutes=np.nan)
    combined = pd.concat(
        [played[["_grp", "player_id", "team_id", "team_game_idx", "minutes"]], synth],
        ignore_index=True)

    ws = RC.weighted_sums(combined, ["minutes"], "team_game_idx", "_grp",
                         half_life_short, half_life_long, w_short)
    is_target = combined["minutes"].isna().to_numpy()
    pos = np.where(is_target)[0]

    tmp = pd.DataFrame({
        "player_id": combined.loc[pos, "player_id"].to_numpy(),
        "_w": ws["_w"][pos], "_n": ws["_n"][pos], "_sum": ws["minutes"][pos],
    })
    out = roster.merge(tmp, on="player_id", how="left")
    out["season"] = season
    out["team_game_idx"] = out["player_id"].map(
        cibles.set_index("player_id")["team_game_idx"])
    out["courant"] = np.where(out["_w"] > 0, out["_sum"] / out["_w"].replace(0, np.nan), np.nan)

    prior = pd.Series(prior_map, dtype=float)
    out["prior_minutes"] = out["player_id"].map(prior).fillna(league_prior)
    out["has_prior"] = out["player_id"].isin(prior.index)
    out["courant"] = out["courant"].fillna(out["prior_minutes"])

    n = out["_n"].fillna(0.0).to_numpy(dtype=float)
    w = n / (n + max(prior_weight_games, 1e-9))
    out["baseline_minutes"] = w * out["courant"] + (1.0 - w) * out["prior_minutes"]
    out["prior_weight"] = 1.0 - w
    out["n_prev"] = n
    return out[["player_id", "team_id", "season", "team_game_idx", "baseline_minutes",
               "n_prev", "prior_minutes", "has_prior", "prior_weight"]]


def predict_pregame_sigma(games: pd.DataFrame, team_games: pd.DataFrame,
                          date: pd.Timestamp, season: str, baseline: pd.DataFrame,
                          half_life_short: float | None = None,
                          half_life_long: float | None = None,
                          w_short: float | None = None,
                          prior_weight_games: float | None = None,
                          presence_window: int | None = None,
                          presence_sigma_boost: float | None = None
                          ) -> pd.DataFrame:
    """`sigma_minutes` pour un match sans box score, même horloge de récence
    que `predict_pregame_baseline`, PLUS un élargissement lié à
    l'irrégularité de présence récente (`config.FORM_PRESENCE_SIGMA_BOOST`) —
    une joueuse qui a souvent sauté des matchs d'équipe récemment est plus
    incertaine que ce que la seule variance de ses minutes JOUÉES suggère,
    même si le rapport d'absence du jour ne signale rien de spécial.

    `baseline` : sortie de `predict_pregame_baseline` (porte déjà
    `team_game_idx`, la cible). Le prior de niveau (`dispersion_prior_by_level`)
    vient de la saison PRÉCÉDENTE — appelant responsable de ne passer que du
    passé, comme pour `walk_forward_dispersion`.
    """
    half_life_short = config.FORM_HALF_LIFE_SHORT if half_life_short is None else half_life_short
    half_life_long = config.FORM_HALF_LIFE_LONG if half_life_long is None else half_life_long
    w_short = config.FORM_SHORT_WEIGHT if w_short is None else w_short
    prior_weight_games = (config.MINUTES_SIGMA_PRIOR_GAMES
                          if prior_weight_games is None else prior_weight_games)
    presence_window = (config.FORM_PRESENCE_WINDOW if presence_window is None
                       else presence_window)
    presence_sigma_boost = (config.FORM_PRESENCE_SIGMA_BOOST
                            if presence_sigma_boost is None else presence_sigma_boost)

    hist = games[games["game_date"] < pd.Timestamp(date)]
    seasons_hist = sorted(hist["season"].unique())
    wf_hist = (walk_forward_baseline(hist, season) if season in seasons_hist
              else hist.iloc[0:0].assign(baseline_minutes=[], minutes=[]))

    prior_levels = (dispersion_prior_by_level(hist, season)
                    if bisect.bisect_left(seasons_hist, season) > 0 else None)

    out = baseline.copy()
    if prior_levels is not None and len(prior_levels):
        sigma_niveau = np.interp(out["baseline_minutes"].to_numpy(),
                                 prior_levels["mid"].to_numpy(),
                                 prior_levels["sigma"].to_numpy())
    else:
        sigma_niveau = np.full(len(out), config.MINUTES_SIGMA_FLOOR)

    # --- variance des résidus, pondérée par récence sur l'horloge d'équipe --
    tgi = PACE.team_game_index(team_games)
    if len(wf_hist):
        wf = wf_hist.merge(tgi[["team_id", "season", "game_id", "team_game_idx"]],
                           on=["team_id", "season", "game_id"], how="inner")
        wf["_grp"] = wf["player_id"].astype(str) + "_" + wf["team_id"].astype(str)
        wf["residu2"] = (wf["minutes"] - wf["baseline_minutes"]) ** 2
    else:
        wf = wf_hist.assign(_grp=[], residu2=[], team_game_idx=[])

    base_grp = out["player_id"].astype(str) + "_" + out["team_id"].astype(str)
    synth = pd.DataFrame({"_grp": base_grp, "team_game_idx": out["team_game_idx"],
                         "residu2": np.nan})
    combined = pd.concat(
        [wf[["_grp", "team_game_idx", "residu2"]] if len(wf) else
         pd.DataFrame(columns=["_grp", "team_game_idx", "residu2"]), synth],
        ignore_index=True)
    ws = RC.weighted_sums(combined, ["residu2"], "team_game_idx", "_grp",
                         half_life_short, half_life_long, w_short)
    pos = np.where(combined["residu2"].isna().to_numpy())[0]
    var_j = np.where(ws["_w"][pos] > 0, ws["residu2"][pos] / np.where(ws["_w"][pos] > 0, ws["_w"][pos], 1.0),
                    np.nan)
    n_hist = ws["_n"][pos]

    var_j = np.where(np.isnan(var_j), sigma_niveau ** 2, var_j)
    w = n_hist / (n_hist + max(prior_weight_games, 1e-9))
    var = w * var_j + (1.0 - w) * sigma_niveau ** 2

    # --- élargissement lié à l'irrégularité de présence récente -------------
    presence = np.ones(len(out))
    for team_id, g in out.groupby("team_id"):
        sched = tgi[(tgi["team_id"] == team_id) & (tgi["season"] == season)]
        team_sched_idx = sched["team_game_idx"].to_numpy()
        for i in g.index:
            pid, target_idx = out.loc[i, "player_id"], out.loc[i, "team_game_idx"]
            joues = wf.loc[(wf["player_id"] == pid) & (wf["team_id"] == team_id),
                           "team_game_idx"].to_numpy() if len(wf) else np.array([])
            rate, _ = RC.presence_rate(team_sched_idx, joues, target_idx, presence_window)
            presence[out.index.get_loc(i)] = rate

    out["taux_presence"] = presence
    boost = 1.0 + presence_sigma_boost * (1.0 - presence)
    out["sigma_niveau"] = sigma_niveau
    out["sigma_minutes"] = np.maximum(np.sqrt(np.clip(var, 0.0, None)) * boost,
                                      config.MINUTES_SIGMA_FLOOR)
    return out


def walk_forward_baseline(games: pd.DataFrame, test_season: str,
                          half_life_games: int | None = None,
                          prior_weight_games: float | None = None
                          ) -> pd.DataFrame:
    """Baseline glissante : pour CHAQUE match de `test_season`, la prédiction
    n'utilise que les matchs strictement antérieurs.

    POURQUOI. La version précédente entraînait sur la seule saison N-1 et
    prédisait toute la saison N avec ce chiffre figé. C'est doublement faux :

    - Ce n'est pas ce que fait la production. Le 15 mars, on connaît tous les
      matchs jusqu'au 14 mars, y compris ceux de la saison en cours. S'en
      priver n'est pas de la prudence temporelle, c'est du gaspillage.
    - Ça crée un trou de couverture énorme. Mesuré : 37 % des lignes de test
      sans baseline — 22,6 % de joueurs transférés (dont on connaît pourtant
      les minutes, sur une autre équipe) et 13,2 % de rookies. Et 53 % de ces
      lignes sont à 20 minutes ou plus : ce ne sont pas des bouts de banc.

    COMMENT. Deux sources, mélangées selon ce qu'on sait vraiment :

    - `courant` — moyenne des minutes pondérée par récence sur les matchs déjà
      joués CETTE saison, dans CETTE équipe. Informatif mais vide en début de
      saison, et remis à zéro à chaque transfert.
    - `prior` — la baseline du joueur la saison précédente, toutes équipes
      confondues. Disponible dès le premier match, mais périmée.

        w = n / (n + prior_weight_games)
        baseline = w * courant + (1 - w) * prior

    Le poids monte avec le nombre de matchs déjà disputés : au 1er match on
    croit le passé, au 40e on croit la saison en cours. Un rookie sans prior
    part de la moyenne de ligue et converge vers lui-même en quelques matchs.

    Aucune information du futur n'est utilisée : le `shift(1)` garantit que le
    match courant n'entre jamais dans sa propre prédiction. Couvert par
    `scenario_walk_forward_sans_fuite` dans test_minutes_synthetic.py, qui
    modifie tout le futur et vérifie que les prédictions passées ne bougent pas.
    """
    half_life_games = (config.MINUTES_HALF_LIFE_GAMES if half_life_games is None
                       else half_life_games)
    prior_weight_games = (config.MINUTES_PRIOR_WEIGHT_GAMES
                          if prior_weight_games is None else prior_weight_games)

    g = games.sort_values(["player_id", "game_date"]).copy()
    played = g["minutes"] > 0

    # --- prior : baseline du joueur sur la saison précédant le test ---------
    seasons = sorted(games["season"].unique())
    idx = seasons.index(test_season)
    prior_map: dict[str, float] = {}
    if idx > 0:
        prev = games[games["season"] == seasons[idx - 1]]
        pb = baseline_minutes(prev, half_life_games)
        # toutes équipes confondues : un transféré garde son historique
        w_games = pb["n_games"].clip(lower=1)
        prior_map = (pb.assign(wm=pb["baseline_minutes"] * w_games)
                     .groupby("player_id")
                     .apply(lambda x: float(x["wm"].sum() / x["n_games"].clip(lower=1).sum()),
                            include_groups=False)
                     .to_dict())

    # Prior de ligue pour les joueurs sans passé : calculé sur les saisons
    # ANTÉRIEURES uniquement. Le calculer sur l'ensemble ferait entrer les
    # minutes du futur dans les prédictions du début de saison — fuite ténue
    # mais réelle, débusquée par scenario_walk_forward_sans_fuite.
    passe = games[games["season"].isin(seasons[:idx]) & played]
    league_prior = float(passe["minutes"].mean()) if len(passe) else \
        float(games.loc[played, "minutes"].mean())

    # --- composante saison en cours, par (joueur, équipe) ------------------
    cur = g[(g["season"] == test_season) & played].copy()
    grp = cur.groupby(["player_id", "team_id"], sort=False)["minutes"]
    cur["ewm_prev"] = grp.transform(
        lambda s: s.shift(1).ewm(halflife=max(half_life_games, 1),
                                 adjust=True).mean())
    cur["n_prev"] = grp.cumcount()

    n = cur["n_prev"].to_numpy(dtype=float)
    w = n / (n + max(prior_weight_games, 1e-9))
    prior = cur["player_id"].map(prior_map)
    cur["prior_minutes"] = prior.fillna(league_prior)
    cur["has_prior"] = prior.notna()
    courant = cur["ewm_prev"].fillna(cur["prior_minutes"])

    cur["baseline_minutes"] = w * courant + (1.0 - w) * cur["prior_minutes"]
    cur["prior_weight"] = 1.0 - w
    return cur[["player_id", "team_id", "season", "game_id", "game_date",
                "minutes", "baseline_minutes", "n_prev", "prior_minutes",
                "has_prior", "prior_weight"]].reset_index(drop=True)


def dispersion_prior_by_level(games: pd.DataFrame, test_season: str) -> pd.DataFrame:
    """Écart-type du résidu de minutes en fonction du NIVEAU de baseline,
    estimé sur la saison précédant `test_season`.

    La dispersion n'est pas uniforme : mesuré sur 2025-26, elle vaut ~8,2 min
    pour un joueur de baseline 15-20 min contre ~5,4 min au-delà de 35. C'est
    logique — un titulaire installé joue ses 34 minutes, un joueur de rotation
    passe de 12 à 28 selon le déroulé du match.

    Estimé sur la saison N-1 uniquement : ce tableau sert de prior aux joueurs
    de la saison N qui n'ont pas encore d'historique, il ne doit donc contenir
    aucune information de la saison N.
    """
    seasons = sorted(games["season"].unique())
    idx = bisect.bisect_left(seasons, test_season)   # saison sans match comprise
    if idx == 0:
        raise ValueError("aucune saison antérieure pour estimer la dispersion.")
    ref = walk_forward_baseline(
        games[games["season"].isin(seasons[:idx])], seasons[idx - 1])
    res = ref["minutes"] - ref["baseline_minutes"]
    band = pd.cut(ref["baseline_minutes"], config.MINUTES_SIGMA_LEVEL_BANDS)
    out = (pd.DataFrame({"band": band, "res": res})
           .groupby("band", observed=True)["res"]
           .agg(["size", "std"]).reset_index())
    out["mid"] = [b.mid for b in out["band"]]
    out["sigma"] = out["std"].clip(lower=config.MINUTES_SIGMA_FLOOR)
    return out[["mid", "size", "sigma"]].sort_values("mid").reset_index(drop=True)


def walk_forward_dispersion(wf: pd.DataFrame, prior_levels: pd.DataFrame,
                            half_life_games: int | None = None,
                            prior_weight_games: float | None = None
                            ) -> pd.DataFrame:
    """Ajoute `sigma_minutes` : l'incertitude sur la prédiction de minutes.

    POURQUOI C'EST LA PIÈCE QUI COMPTE. La courbe P(DD) en fonction des minutes
    est en S — convexe en bas, concave en haut. Donc la probabilité de la
    moyenne n'est PAS la moyenne des probabilités. Un pivot prédit à 28 minutes
    « à ±3 près » et le même « à ±7 près » n'ont pas le même P(DD), même
    baseline identique. Sans sigma, tout le pipeline aval calcule une
    probabilité fausse même avec une moyenne parfaite. C'est la traduction
    chiffrée de l'exigence « une distribution, pas un scalaire ».

    COMMENT. Même logique que la baseline : ce qu'on sait du joueur, mélangé à
    ce qu'on sait de son niveau.

    - Composante joueur : moyenne mobile pondérée des résidus AU CARRÉ déjà
      observés. Le carré et non l'écart absolu, parce que c'est la variance qui
      s'additionne et se mélange linéairement.
    - Prior de niveau : `dispersion_prior_by_level`, interpolé sur la baseline.

        sigma = sqrt( w * var_joueur + (1 - w) * sigma_niveau^2 )

    Le mélange se fait sur les VARIANCES, pas sur les écarts-types.

    La dispersion propre au joueur est un vrai signal, pas du bruit : la
    corrélation entre son écart-type de première moitié de saison et celui de
    seconde moitié vaut +0,46 sur 413 joueurs. Elle mérite donc d'être estimée
    par joueur, mais avec plus de matchs que la moyenne — d'où un
    `MINUTES_SIGMA_PRIOR_GAMES` plus élevé que pour la baseline.

    Aucune information du futur : le `shift(1)` sur les résidus garantit que le
    match courant n'entre pas dans sa propre incertitude.
    """
    half_life_games = (config.MINUTES_SIGMA_HALF_LIFE_GAMES
                       if half_life_games is None else half_life_games)
    prior_weight_games = (config.MINUTES_SIGMA_PRIOR_GAMES
                          if prior_weight_games is None else prior_weight_games)

    out = wf.sort_values(["player_id", "game_date"]).copy()
    out["residu"] = out["minutes"] - out["baseline_minutes"]

    grp = out.groupby("player_id", sort=False)["residu"]
    out["var_joueur"] = grp.transform(
        lambda s: (s.shift(1) ** 2).ewm(halflife=max(half_life_games, 1),
                                        adjust=True).mean())
    out["n_res"] = grp.cumcount()

    sigma_niveau = np.interp(out["baseline_minutes"].to_numpy(),
                             prior_levels["mid"].to_numpy(),
                             prior_levels["sigma"].to_numpy())
    n = out["n_res"].to_numpy(dtype=float)
    w = n / (n + max(prior_weight_games, 1e-9))
    var_j = out["var_joueur"].fillna(pd.Series(sigma_niveau ** 2,
                                               index=out.index)).to_numpy()

    var = w * var_j + (1.0 - w) * sigma_niveau ** 2
    out["sigma_niveau"] = sigma_niveau
    out["sigma_minutes"] = np.maximum(np.sqrt(var), config.MINUTES_SIGMA_FLOOR)
    return out.reset_index(drop=True)
