"""Taux par possession, glissants et régularisés."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config, recency as RC
from ..possessions import pace as PACE


def _k_par_categorie(passe: pd.DataFrame, cat: str) -> float:
    """Poids du prior, EXPRIMÉ EN POSSESSIONS.

    Conjugaison Gamma-Poisson : le taux régularisé vaut

        taux = (compteurs observés + taux_prior × K) / (possessions + K)

    K est donc « le nombre de possessions de crédit qu'on accorde au prior ».
    À K = 300, il faut environ 300 possessions — une quinzaine de matchs pour
    un titulaire — avant que les données de la saison en cours pèsent autant
    que le passé.

    Estimé par méthode des moments sur les saisons antérieures :

        K = variance_intra_joueur / variance_inter_joueurs

    Une ligue où tous les joueurs auraient le même taux a une variance inter
    nulle, donc K infini, donc aucun crédit accordé aux données individuelles.
    C'est le comportement voulu, et il tombe tout seul.
    """
    g = passe.groupby("player_id").agg(
        c=(cat, "sum"), p=("poss", "sum"), n=("poss", "size"))
    g = g[g["n"] >= config.RATES_MIN_GAMES_PRIOR]
    if len(g) < 10:
        return float(config.RATES_PRIOR_POSS_DEFAUT)
    taux = g["c"] / g["p"].clip(lower=1.0)
    var_inter = float(taux.var(ddof=1))
    # Bruit d'échantillonnage d'un taux poissonien : var(c/p) ~ taux / p.
    var_bruit = float((taux / g["p"].clip(lower=1.0)).mean())
    tau2 = max(var_inter - var_bruit, 1e-12)
    taux_moyen = float(taux.mean())
    # K = variance intra ramenée à la même échelle / variance vraie inter.
    return float(np.clip(taux_moyen / tau2, 20.0, 5000.0))


def _k_saison_a_saison(passe: pd.DataFrame, cat: str) -> float:
    """Poids du prior (en possessions) quand le prior est LE TAUX DU JOUEUR LA
    SAISON PRÉCÉDENTE (audit Avdija, DECISIONS 2026-10-23, candidat mesuré).

    `_k_par_categorie` mesure la dispersion ENTRE joueurs (pivot contre
    meneur) : le bon K quand le prior est la moyenne de la ligue, beaucoup trop
    faible quand le prior est le passé du joueur lui-même. Ici, l'erreur du
    prior est l'écart entre le vrai taux de la saison s+1 et le taux OBSERVÉ
    en s (variation réelle + bruit de s). Gamma-Poisson à variance de prior
    proportionnelle au taux, τ²_i = c · r_s,i :

        c = moyenne[ ((r_s+1 − r_s)² − r_s+1 / p_s+1) / r_s ],   K = 1 / c

    (on retire le bruit poissonien de r_s+1, pas celui de r_s qui fait partie
    de l'erreur du prior). Paires de saisons consécutives d'un même joueur,
    chacune >= RATES_MIN_GAMES_PRIOR matchs.
    """
    g = passe.groupby(["player_id", "season"]).agg(
        c=(cat, "sum"), p=("poss", "sum"), n=("poss", "size")).reset_index()
    g = g[g["n"] >= config.RATES_MIN_GAMES_PRIOR]
    saisons = sorted(g["season"].unique())
    rang = {s: i for i, s in enumerate(saisons)}
    g["r"] = g["c"] / g["p"].clip(lower=1.0)
    g["rang"] = g["season"].map(rang)
    nxt = g.assign(rang=g["rang"] - 1)
    m = g.merge(nxt, on=["player_id", "rang"], suffixes=("_0", "_1"))
    m = m[m["r_0"] > 0]
    if len(m) < 10:
        return float(config.RATES_PRIOR_POSS_DEFAUT)
    c = float((((m["r_1"] - m["r_0"]) ** 2 - m["r_1"] / m["p_1"].clip(lower=1.0)) / m["r_0"]).mean())
    return float(np.clip(1.0 / max(c, 1e-12), 20.0, 5000.0))


def _k(passe: pd.DataFrame, cat: str) -> float:
    """K selon `config.RATES_K_METHODE` : 'inter' (historique, entre joueurs)
    ou 'saison' (saison à saison, candidat du 23/10/2026)."""
    if config.RATES_K_METHODE == "saison":
        return _k_saison_a_saison(passe, cat)
    return _k_par_categorie(passe, cat)


def opponent_rebound_factor(team_game: pd.DataFrame, game_pace: pd.DataFrame,
                            test_season: str) -> pd.DataFrame:
    """Facteur de rebonds concédés par l'adversaire, connu avant le match.

    Les équipes ne concèdent pas toutes autant de rebonds : l'amplitude mesurée
    est de 15 % entre la plus généreuse et la plus avare, et le classement est
    stable d'une moitié de saison à l'autre (corrélation +0,585). Un intérieur
    qui affronte une équipe qui abandonne le rebond défensif en récupère
    davantage, à jeu égal.

        facteur = (rebonds concédés par possession par l'adversaire)
                  / (moyenne de ligue)

    Estimé en expansion sur la saison en cours, décalé d'un match. Le shrinkage
    vers 1 protège les premiers matchs, où quelques rencontres ne disent rien
    de l'identité défensive d'une équipe.
    """
    t = team_game.merge(game_pace[["game_id", "pace"]], on="game_id")
    t["poss_eq"] = t["pace"] * (t["minutes"] / 5.0) / 48.0
    adv = t[["game_id", "team_id", "reb"]].rename(
        columns={"team_id": "opp_id", "reb": "reb_concedes"})
    m = t.merge(adv, on="game_id")
    m = m[m["team_id"] != m["opp_id"]].copy()
    # `rc` = rebonds que l'ÉQUIPE `team_id` concède à son adversaire, par
    # possession. C'est la propriété défensive de team_id.
    m["rc"] = m["reb_concedes"] / m["poss_eq"].clip(lower=1e-6)

    m = m[m["season"] == test_season].sort_values("game_date")
    if m.empty:
        return m.assign(facteur_reb=[])
    m["lg"] = m["rc"].expanding().mean().shift(1).bfill()
    m = m.sort_values(["team_id", "game_date"])
    grp = m.groupby("team_id", sort=False)["rc"]
    m["moy"] = grp.transform(lambda s: s.shift(1).expanding().mean())
    m["n_prev"] = grp.cumcount()

    n = m["n_prev"].to_numpy(dtype=float)
    w = n / (n + config.RATES_OPP_PRIOR_GAMES)
    moy = m["moy"].fillna(m["lg"]).to_numpy()
    lg = m["lg"].to_numpy()
    rc_shrunk = lg + w * (moy - lg)
    m["facteur_reb"] = rc_shrunk / np.maximum(lg, 1e-9)
    return m[["game_id", "team_id", "season", "game_date", "facteur_reb"]]


def walk_forward_rates(games: pd.DataFrame, test_season: str,
                       prior_par_archetype: pd.DataFrame | None = None,
                       half_life_games: float | None = None
                       ) -> pd.DataFrame:
    """Taux par possession de chaque joueur, pour chaque match de `test_season`.

    `games` doit porter une colonne `poss` (cf. module `possessions`) et les
    colonnes de `config.CATEGORIES`.

    Trois couches, de la plus informative à la plus générique :

    1. les compteurs déjà accumulés par le joueur CETTE saison, PONDÉRÉS PAR
       RÉCENCE (décroissance exponentielle, demi-vie `half_life_games`) ;
    2. son taux de la saison précédente, toutes équipes confondues ;
    3. la moyenne de son archétype, pour un joueur sans passé.

    Les couches 2 et 3 forment le prior, la couche 1 l'écrase progressivement
    selon la conjugaison Gamma-Poisson. Aucune information du futur : les
    compteurs de la saison en cours sont décalés d'un match.

    POURQUOI LA PONDÉRATION. Avant le 06/08/2026, la couche 1 était une somme
    cumulée BRUTE (poids égal, match 1 de la saison = match d'hier) : aucun
    signal de forme récente n'était capté sur les taux, seulement sur les
    minutes (`minutes.rotation`, déjà pondéré par récence). `s.ewm(halflife=
    ..., adjust=True).sum()` remplace `s.cumsum()` par une somme identique en
    esprit mais où chaque match pèse `0,5 ** (matchs_écoulés / half_life)` —
    même mécanisme que `rotation.baseline_minutes`, appliqué ici aux
    compteurs ET aux possessions (numérateur ET dénominateur du taux, pour
    que le ratio reste un taux par possession cohérent).
    """
    half_life_games = (config.RATES_HALF_LIFE_GAMES if half_life_games is None
                       else half_life_games)
    saisons = sorted(games["season"].unique())
    idx = saisons.index(test_season)
    passe = games[games["season"].isin(saisons[:idx])]

    ks = {c: _k(passe, c) if len(passe) else
          config.RATES_PRIOR_POSS_DEFAUT for c in config.CATEGORIES}

    # --- prior : taux du joueur la saison précédente ------------------------
    prior = {}
    if idx > 0:
        prec = games[games["season"] == saisons[idx - 1]]
        g = prec.groupby("player_id").agg(
            p=("poss", "sum"), **{c: (c, "sum") for c in config.CATEGORIES})
        for c in config.CATEGORIES:
            prior[c] = (g[c] / g["p"].clip(lower=1.0)).to_dict()

    moy_ligue = {c: float(passe[c].sum() / max(passe["poss"].sum(), 1.0))
                 if len(passe) else 0.0 for c in config.CATEGORIES}

    cur = games[games["season"] == test_season].sort_values(
        ["player_id", "game_date"]).copy()
    grp = cur.groupby("player_id", sort=False)

    out = cur[["player_id", "team_id", "season", "game_id", "game_date",
               "poss"] + list(config.CATEGORIES)].copy()
    if half_life_games is None:
        # Profil NBA : somme cumulée brute, code de `DxD_algo` à l'identique.
        cumul = lambda s: s.shift(1).cumsum()
    else:
        hl = max(half_life_games, 1e-6)
        cumul = lambda s: s.shift(1).ewm(halflife=hl, adjust=True).sum()
    out["poss_cum"] = grp["poss"].transform(cumul).fillna(0.0)

    for c in config.CATEGORIES:
        cum = grp[c].transform(cumul).fillna(0.0)
        p_prior = cur["player_id"].map(prior.get(c, {}))
        if prior_par_archetype is not None and "archetype" in cur.columns:
            secours = cur["archetype"].map(
                prior_par_archetype.set_index("archetype")[c].to_dict())
            p_prior = p_prior.fillna(secours)
        p_prior = p_prior.fillna(moy_ligue[c]).to_numpy()

        k = ks[c]
        out[f"taux_{c}"] = ((cum.to_numpy() + p_prior * k)
                            / (out["poss_cum"].to_numpy() + k))
        out[f"prior_{c}"] = p_prior
    out.attrs["K"] = ks
    return out.reset_index(drop=True)


def predict_pregame_rates(games: pd.DataFrame, team_games: pd.DataFrame,
                          date: pd.Timestamp, season: str, roster: pd.DataFrame,
                          archetype_of: dict | None = None,
                          prior_par_archetype: pd.DataFrame | None = None,
                          half_life_short: float | None = None,
                          half_life_long: float | None = None,
                          w_short: float | None = None
                          ) -> pd.DataFrame:
    """Taux par possession pour un match qui n'a pas encore de box score.

    Horloge du calendrier D'ÉQUIPE (`recency.py`), même mécanisme que
    `rotation.predict_pregame_baseline`, PAS l'ancienne horloge « matchs
    joués ».

    **Revenu sur cette décision le 08/08/2026, à la demande explicite
    de l'auteur.** Le 06/08/2026, un balayage RMSE moyen (`sweep_form_rates.py`)
    avait montré qu'une demi-vie courte n'améliore PAS la prédiction
    moyenne des taux — conclusion qui reste vraie, mais qui répond à la
    mauvaise question. L'objectif ici n'est pas de mieux prédire le cas
    TYPIQUE (ce que mesure un RMSE moyen), c'est de repérer les cas RARES
    où une joueuse gagne du temps de jeu ET de la production récemment,
    plus vite que les algorithmes de pricing (moins sophistiqués sur ce
    marché que sur foot/tennis) ne l'intègrent. Un signal qui dégrade le
    RMSE moyen peut très bien être exactement le bon signal pour détecter
    des cas exceptionnels — ce n'est pas contradictoire, c'est une bascule
    d'objectif assumée, pas mesurée par le RMSE (cf. `docs/DECISIONS.md`, 2026-08-08).

    `roster` : DataFrame `player_id, team_id` — une ligne en sortie par
    joueuse, même sans historique (retombe sur le prior d'archétype ou de
    ligue).
    """
    half_life_short = config.FORM_HALF_LIFE_RATES if half_life_short is None else half_life_short
    half_life_long = config.FORM_HALF_LIFE_LONG if half_life_long is None else half_life_long
    w_short = config.FORM_SHORT_WEIGHT if w_short is None else w_short

    hist = games[games["game_date"] < pd.Timestamp(date)]
    seasons = sorted(hist["season"].unique())
    idx = seasons.index(season) if season in seasons else len(seasons)
    passe = hist[hist["season"].isin(seasons[:idx])]

    ks = {c: _k(passe, c) if len(passe) else
          config.RATES_PRIOR_POSS_DEFAUT for c in config.CATEGORIES}

    prior = {}
    if idx > 0:
        prec = hist[hist["season"] == seasons[idx - 1]]
        g = prec.groupby("player_id").agg(
            p=("poss", "sum"), **{c: (c, "sum") for c in config.CATEGORIES})
        for c in config.CATEGORIES:
            prior[c] = (g[c] / g["p"].clip(lower=1.0)).to_dict()

    moy_ligue = {c: float(passe[c].sum() / max(passe["poss"].sum(), 1.0))
                 if len(passe) else 0.0 for c in config.CATEGORIES}

    roster = roster[["player_id", "team_id"]].drop_duplicates("player_id").copy()
    tgi = PACE.team_game_index(team_games)
    tgi_season = tgi[tgi["season"] == season]
    next_idx = tgi_season.groupby("team_id")["team_game_idx"].max().add(1)
    roster["team_game_idx"] = roster["team_id"].map(next_idx).fillna(0.0)

    cur = (hist[hist["season"] == season]
          .merge(tgi_season[["team_id", "game_id", "team_game_idx"]],
                 on=["team_id", "game_id"], how="inner"))
    cur["_grp"] = cur["player_id"].astype(str) + "_" + cur["team_id"].astype(str)
    roster["_grp"] = roster["player_id"].astype(str) + "_" + roster["team_id"].astype(str)

    value_cols = ["poss", *config.CATEGORIES]
    synth = roster[["_grp", "team_game_idx"]].copy()
    for c in value_cols:
        synth[c] = np.nan
    combined = pd.concat(
        [cur[["_grp", "team_game_idx", *value_cols]] if len(cur) else
         pd.DataFrame(columns=["_grp", "team_game_idx", *value_cols]), synth],
        ignore_index=True)

    ws = RC.weighted_sums(combined, value_cols, "team_game_idx", "_grp",
                         half_life_short, half_life_long, w_short)
    pos = np.where(combined["poss"].isna().to_numpy())[0]

    out = roster.set_index("player_id")
    out["poss_cum"] = pd.Series(ws["poss"][pos], index=roster["player_id"].to_numpy())
    for c in config.CATEGORIES:
        cnt = pd.Series(ws[c][pos], index=roster["player_id"].to_numpy())
        p_prior = pd.Series(prior.get(c, {}), dtype=float).reindex(out.index)
        if prior_par_archetype is not None and archetype_of is not None:
            arch = out.index.to_series().map(archetype_of)
            secours = arch.map(prior_par_archetype.set_index("archetype")[c].to_dict())
            p_prior = p_prior.fillna(secours)
        p_prior = p_prior.fillna(moy_ligue[c])
        k = ks[c]
        out[f"taux_{c}"] = ((cnt.to_numpy() + p_prior.to_numpy() * k)
                            / (out["poss_cum"].to_numpy() + k))
        out[f"prior_{c}"] = p_prior.to_numpy()
    out.attrs["K"] = ks
    return out.reset_index()


def season_dd_rate(games: pd.DataFrame, season: str) -> pd.DataFrame:
    """Taux de double-double RÉEL (compté sur les box scores, pas prédit)
    par joueuse, sur `season` entière à date.

    Sert de référence "habituelle" à comparer au P(DD) recalibré par la
    forme récente (`predict_pregame_rates`, horloge courte depuis le
    08/08/2026) : un grand écart entre les deux est exactement le signal
    que l'auteur veut voir ressortir — une joueuse habituellement discrète qui
    grappille du temps de jeu et de la production récemment. Partagé avec
    `scripts/prep_slate_template.py` (même calcul, même colonne).
    """
    cur = games[games["season"] == season].copy()
    cur["dd"] = (((cur["pts"] >= config.DD_THRESHOLD).astype(int)
                 + (cur["reb"] >= config.DD_THRESHOLD).astype(int)
                 + (cur["ast"] >= config.DD_THRESHOLD).astype(int)) >= 2)
    g = cur.groupby("player_id").agg(n_games=("dd", "size"), n_dd=("dd", "sum"))
    g["taux_dd_saison"] = g["n_dd"] / g["n_games"].clip(lower=1)
    return g.reset_index()


def predict_counts(rates: pd.DataFrame, facteur_reb: pd.Series | None = None
                   ) -> pd.DataFrame:
    """Compteurs attendus = taux × possessions, rebonds ajustés de l'adversaire.

    L'ajustement adverse ne s'applique qu'aux rebonds. Ce n'est pas un oubli
    pour les points et les passes : leur dépendance à l'adversaire passe par la
    défense globale, pas par une ressource disputée et dénombrable comme le
    ballon au rebond. Un facteur symétrique y serait de la décoration.

    L'ajustement n'est appliqué que si `config.RATES_APPLY_OPP_REB` est vrai.
    Il est désactivé par défaut : mesuré sur 2025-26, il dégrade légèrement la
    probabilité au seuil (ECE 0,28 -> 0,30 pt, Brier 0,04407 -> 0,04423) alors
    même qu'il déplace les probabilités de 2,44 pt en moyenne dans la zone de
    bascule. Voir le commentaire de `config.RATES_APPLY_OPP_REB`.
    """
    out = rates.copy()
    for c in config.CATEGORIES:
        out[f"pred_{c}"] = out[f"taux_{c}"] * out["poss"]
    if facteur_reb is not None and config.RATES_APPLY_OPP_REB:
        out["pred_reb"] = out["pred_reb"] * np.asarray(facteur_reb, dtype=float)
    return out
