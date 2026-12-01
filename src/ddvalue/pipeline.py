"""Assemblage de la chaîne complète, pour une soirée donnée.

    disponibilité -> minutes -> possessions -> taux -> compteurs -> joint -> P(DD)

Module plutôt que script, parce que `storage` devra l'appeler chaque soir et
qu'un test de fuite temporelle doit pouvoir s'exécuter dessus sans passer par
la base.

DEUX PRINCIPES NON NÉGOCIABLES ICI.

**1. Rien après la date visée.** Toutes les entrées sont tronquées à
`game_date <= date`. Les fonctions glissantes décalent ensuite d'un match, si
bien que le match du soir n'entre jamais dans sa propre prédiction. Vérifié par
`scripts/test_pipeline_synthetic.py`, qui falsifie tout le futur et exige que
la liste du soir ne bouge pas d'un iota.

**2. On intègre sur la distribution de minutes, on ne branche pas la moyenne.**
La courbe P(DD) en fonction des minutes est en S, donc la probabilité de la
moyenne n'est pas la moyenne des probabilités. Mesuré : ignorer la dispersion
coûte 3,57 pt d'écart absolu médian sur le segment cible et fait passer l'ECE
de 2,86 à 5,38 pt. Le Monte-Carlo tire donc les minutes ET les uniformes de la
copule dans la même boucle.

LIMITE ASSUMÉE, à lire avant tout usage réel. La liste des joueurs qui vont
jouer est ici prise dans le box score du match — donc connue après coup. En
production elle viendra du rapport d'absence officiel. Tout le reste (minutes,
taux, pace, corrélations) est bien estimé sans regarder le futur ; seule la
composition l'est. C'est le même compromis que le backtest du module minutes,
et il ne fausse pas les probabilités, seulement la liste des lignes produites.
"""

from __future__ import annotations

import bisect

import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .analysis import exp0_dependence as exp0
from .ingest import availability as AV
from .joint import copula as J
from .marginals import counts as M
from .minutes import rotation
from .minutes import reallocation as RA
from .possessions import pace as P
from .rates import player_rates as R


def pregame_game_id(date, team_id, opp_team_id) -> str:
    """Identifiant d'un match sans box score encore, le même pour les deux
    équipes. Repris par le journal (`bet.game_ref`)."""
    t, o = int(team_id), int(opp_team_id)
    return f"PREGAME-{pd.Timestamp(date).date()}-{min(t, o)}-{max(t, o)}"


def _tirer_uniformes(R_mat: np.ndarray, n_sims: int, rng) -> np.ndarray:
    vals, vecs = np.linalg.eigh(R_mat)
    L = vecs @ np.diag(np.sqrt(np.clip(vals, 1e-12, None)))
    return stats.norm.cdf(rng.standard_normal((n_sims, R_mat.shape[0])) @ L.T)


def predict_slate(player_games: pd.DataFrame, team_games: pd.DataFrame,
                  date: pd.Timestamp, n_sims: int | None = None,
                  seed: int = 5,
                  availability: pd.DataFrame | None = None) -> pd.DataFrame:
    """Probabilités de double-double pour tous les joueurs alignés le `date`.

    `player_games` et `team_games` peuvent contenir n'importe quel historique :
    la troncature à la date est faite ici, pas par l'appelant.

    `availability` : lignes (player_id, status[, captured_at]) issues du
    rapport d'absence du jour. La disponibilité est TIRÉE dans le Monte-Carlo,
    pas appliquée en facteur : un joueur à P(joue) = 0,5 joue dans la moitié
    des simulations et pas dans l'autre, ce qui rend sa distribution de
    compteurs bimodale — exactement ce qu'un pricing en scénario unique rate.
    Un joueur absent du rapport joue avec probabilité 1. Si plusieurs versions
    du rapport sont fournies, la plus récente (`captured_at`) fait foi.
    """
    n_sims = config.JOINT_N_SIMS if n_sims is None else n_sims
    date = pd.Timestamp(date)

    pg = player_games[player_games["game_date"] <= date].copy()
    tg = team_games[team_games["game_date"] <= date].copy()
    if pg.empty or (pg["game_date"] == date).sum() == 0:
        return pd.DataFrame()

    saison = pg.loc[pg["game_date"] == date, "season"].iloc[0]
    saisons = sorted(pg["season"].unique())
    if saisons.index(saison) == 0:
        raise ValueError("Il faut au moins une saison antérieure pour les priors.")

    gp = P.game_pace(tg)
    hist = pg[pg["minutes"] > 0].merge(gp[["game_id", "pace"]], on="game_id")
    hist["poss"] = hist["pace"] * hist["minutes"] / 48.0

    # --- minutes : moyenne ET dispersion, glissantes ------------------------
    wf = rotation.walk_forward_baseline(pg, saison)
    wf = rotation.walk_forward_dispersion(
        wf, rotation.dispersion_prior_by_level(pg, saison))

    # --- pace attendu du match ---------------------------------------------
    wfp = P.walk_forward_pace(tg, saison)

    # --- taux par possession -----------------------------------------------
    taux = R.walk_forward_rates(hist, saison)

    # --- calibration des marginales et corrélations, sur le PASSÉ ----------
    idx = saisons.index(saison)
    passe_hist = hist[hist["season"].isin(saisons[:idx])]
    passe = R.predict_counts(
        R.walk_forward_rates(passe_hist, saisons[idx - 1]).query("poss_cum > 0"))

    flags = pg.assign(**{f"f_{c}": (pg[c] >= config.DD_THRESHOLD).astype(int)
                         for c in config.CATEGORIES})
    flags["f_dd"] = (sum(flags[f"f_{c}"] for c in config.CATEGORIES) >= 2).astype(int)
    summ = exp0.player_season_summary(flags[flags["season"] != saison])
    arch = (summ[summ["season"] == saisons[idx - 1]]
            .set_index("player_id")["archetype"].to_dict())
    defaut = summ["archetype"].value_counts().idxmax()
    passe = passe.assign(archetype=[arch.get(p, defaut) for p in passe["player_id"]])

    disp = M.fit_by_archetype(passe)
    corr = J.correlation_by_archetype(passe, disp["_global"])

    # --- la soirée ----------------------------------------------------------
    soir = taux[taux["game_date"] == date].copy()
    soir = soir[soir["poss_cum"] > 0]
    soir = soir.merge(wf[["player_id", "game_id", "baseline_minutes",
                          "sigma_minutes"]], on=["player_id", "game_id"])
    soir = soir.merge(wfp[["game_id", "team_id", "pace_prevu"]],
                      on=["game_id", "team_id"])
    if soir.empty:
        return soir
    soir["archetype"] = [arch.get(p, defaut) for p in soir["player_id"]]

    return _simulate_dd(soir, disp, corr, availability, n_sims, seed)


def _simulate_dd(soir: pd.DataFrame, disp: dict, corr: dict,
                 availability: pd.DataFrame | None, n_sims: int, seed: int
                 ) -> pd.DataFrame:
    """Monte-Carlo minutes + copule -> P(DD), partagé par `predict_slate`
    (rejoue une soirée déjà jouée) et `predict_pregame_slate` (soirée à
    venir). `soir` doit porter : player_id, archetype, baseline_minutes,
    sigma_minutes, pace_prevu, taux_pts/reb/ast.
    """
    soir = soir.copy()

    # --- disponibilité déclarée --------------------------------------------
    soir["status"] = None
    soir["p_joue"] = 1.0
    if availability is not None and len(availability):
        av = availability.dropna(subset=["player_id"]).copy()
        if "captured_at" in av.columns:
            av = av.sort_values("captured_at")
        av = av.drop_duplicates("player_id", keep="last")
        statuts = av.set_index(av["player_id"].astype("int64"))["status"]
        soir["status"] = soir["player_id"].astype("int64").map(statuts)
        connu = soir["status"].notna()
        soir.loc[connu, "p_joue"] = AV.p_play(soir.loc[connu, "status"]).to_numpy()

    rng = np.random.default_rng(seed)
    mins = rng.normal(soir["baseline_minutes"].to_numpy()[:, None],
                      soir["sigma_minutes"].to_numpy()[:, None],
                      (len(soir), n_sims))
    mins = np.clip(mins, 0.0, 48.0)

    # Tirage de la disponibilité, dans la même boucle que les minutes, mais
    # sur un GÉNÉRATEUR SÉPARÉ. Si le tirage consommait le flux principal, il
    # décalerait les uniformes de la copule pour TOUS les joueurs, y compris
    # ceux sans statut — mesuré : jusqu'à 2,45 pt de dérive sur des joueurs
    # que le rapport ne mentionne même pas. Avec un flux dédié, un joueur sans
    # statut produit exactement la même sortie avec ou sans rapport.
    p_joue = soir["p_joue"].to_numpy()
    # Minutes SI le joueur joue : sert à P(DD | joue), la probabilité qui
    # compte quand un pari sur un non-partant est remboursé (amendement du
    # 03/10/2026). Mêmes tirages, aucun tirage supplémentaire : p_dd inchangé.
    poss_joue = soir["pace_prevu"].to_numpy()[:, None] * mins / 48.0
    incertain = p_joue < 1.0
    if incertain.any():
        rng_dispo = np.random.default_rng(seed + 1_000_003)
        joue = rng_dispo.uniform(0.0, 1.0, (len(soir), n_sims)) < p_joue[:, None]
        mins = mins * joue
    poss = soir["pace_prevu"].to_numpy()[:, None] * mins / 48.0

    p_cop = np.empty(len(soir))
    p_cop_joue = np.empty(len(soir))
    p_ind = np.empty(len(soir))
    p_marg_moy = np.zeros((len(soir), 3))
    mu_marg_moy = np.zeros((len(soir), 3))

    for a, g in soir.groupby("archetype"):
        pos = soir.index.get_indexer(g.index)
        dd = disp.get(str(a), disp["_global"])
        U_c = _tirer_uniformes(corr.get(str(a), corr["_global"]), n_sims, rng)
        U_i = rng.uniform(0.0, 1.0, (n_sims, 3))

        depasse_c = np.zeros((len(pos), n_sims), dtype=np.int8)
        depasse_i = np.zeros((len(pos), n_sims), dtype=np.int8)
        for i, c in enumerate(config.CATEGORIES):
            mu = (soir[f"taux_{c}"].to_numpy()[pos][:, None] * poss[pos]
                  * dd[c].biais)
            k, pp = M.nb_params(mu, dd[c].phi)
            p_seuil = stats.nbinom.sf(config.DD_THRESHOLD - 1, k, pp)
            p_marg_moy[pos, i] = p_seuil.mean(axis=1)
            mu_marg_moy[pos, i] = mu.mean(axis=1)
            depasse_c += (U_c[None, :, i] < p_seuil).astype(np.int8)
            depasse_i += (U_i[None, :, i] < p_seuil).astype(np.int8)
        p_cop[pos] = (depasse_c >= 2).mean(axis=1)
        p_ind[pos] = (depasse_i >= 2).mean(axis=1)

        # P(DD | joue) des joueurs à statut incertain : mêmes uniformes de
        # copule, minutes non annulées. Ailleurs, P(DD | joue) = P(DD).
        sel = pos[incertain[pos]]
        if len(sel):
            dep_j = np.zeros((len(sel), n_sims), dtype=np.int8)
            for i, c in enumerate(config.CATEGORIES):
                mu = (soir[f"taux_{c}"].to_numpy()[sel][:, None] * poss_joue[sel]
                      * dd[c].biais)
                k, pp = M.nb_params(mu, dd[c].phi)
                p_seuil = stats.nbinom.sf(config.DD_THRESHOLD - 1, k, pp)
                dep_j += (U_c[None, :, i] < p_seuil).astype(np.int8)
            p_cop_joue[sel] = (dep_j >= 2).mean(axis=1)

    soir["minutes_prevues"] = soir["baseline_minutes"]
    soir["sigma"] = soir["sigma_minutes"]
    for i, c in enumerate(config.CATEGORIES):
        soir[f"p_{c}"] = p_marg_moy[:, i]
        soir[f"pred_{c}"] = mu_marg_moy[:, i]
    soir["p_dd"] = p_cop
    soir["p_dd_joue"] = np.where(incertain, p_cop_joue, p_cop)
    soir["p_dd_indep"] = p_ind
    soir["ecart_pt"] = 100.0 * (p_cop - p_ind)
    return soir.reset_index(drop=True)


def predict_pregame_slate(player_games: pd.DataFrame, team_games: pd.DataFrame,
                          date: pd.Timestamp, roster: pd.DataFrame,
                          matchups: list[tuple[int, int]],
                          season: str | None = None, n_sims: int | None = None,
                          seed: int = 5,
                          availability: pd.DataFrame | None = None) -> pd.DataFrame:
    """Probabilités de double-double pour un match SANS box score encore.

    Contrepartie de `predict_slate` pour un usage réel avant le coup d'envoi.
    Toutes les briques qui, dans `predict_slate`, rejouent une saison ligne
    par ligne avec `shift(1)` (baseline minutes, pace, taux) sont ici
    remplacées par leurs équivalents `predict_pregame_*` : même formule,
    évaluée une fois sur tout l'historique strictement antérieur à `date`
    plutôt que sur un match déjà connu. La simulation Monte-Carlo/copule
    (`_simulate_dd`) est PARTAGÉE avec `predict_slate`, donc testée par les
    mêmes garde-fous une fois assemblée.

    `roster` : DataFrame `player_id, team_id` — qui est susceptible de jouer
    ce soir, et pour qui. À la charge de l'appelant (ex : la liste des
    joueuses cotées par l'opérateur, ou un roster récent une fois le module
    calendrier branché) — cette fonction ne devine pas qui est aligné.
    `matchups` : liste `(team_id, opp_team_id)` de la soirée.
    `season` : saison de la soirée ; par défaut celle du calendrier de la
    ligue (`config.saison_de`), refusée si absente de `config.SEASONS`. Jamais
    « la saison du dernier match en base » : le soir d'ouverture, ce serait la
    saison précédente (audit 2026-10, C4).
    """
    n_sims = config.JOINT_N_SIMS if n_sims is None else n_sims
    date = pd.Timestamp(date)
    if season is None:
        season = config.saison_de(date)
        if season not in config.SEASONS:
            raise ValueError(
                f"saison {season} (soirée du {date.date()}) absente de SEASONS "
                f"du profil {config.LEAGUE} : l'ajouter et ingérer avant toute liste.")

    pg = player_games[player_games["game_date"] < date].copy()
    tg = team_games[team_games["game_date"] < date].copy()
    if pg.empty:
        return pd.DataFrame()

    saisons = sorted(pg["season"].unique())
    # Rang de la saison visée parmi celles en base, qu'elle y ait déjà des
    # matchs ou non (soirée d'ouverture : aucun).
    idx = bisect.bisect_left(saisons, season)
    if idx == 0:
        raise ValueError("Il faut au moins une saison antérieure pour les priors.")

    gp = P.game_pace(tg)
    hist = pg[pg["minutes"] > 0].merge(gp[["game_id", "pace"]], on="game_id")
    hist["poss"] = hist["pace"] * hist["minutes"] / 48.0

    # --- archétypes de la saison précédente, comme predict_slate ------------
    passe_hist = hist[hist["season"].isin(saisons[:idx])]
    passe = R.predict_counts(
        R.walk_forward_rates(passe_hist, saisons[idx - 1]).query("poss_cum > 0"))

    flags = pg.assign(**{f"f_{c}": (pg[c] >= config.DD_THRESHOLD).astype(int)
                         for c in config.CATEGORIES})
    flags["f_dd"] = (sum(flags[f"f_{c}"] for c in config.CATEGORIES) >= 2).astype(int)
    summ = exp0.player_season_summary(flags[flags["season"] != season])
    arch = (summ[summ["season"] == saisons[idx - 1]]
            .set_index("player_id")["archetype"].to_dict())
    defaut = summ["archetype"].value_counts().idxmax()
    passe = passe.assign(archetype=[arch.get(p, defaut) for p in passe["player_id"]])

    disp = M.fit_by_archetype(passe)
    corr = J.correlation_by_archetype(passe, disp["_global"])

    # --- la soirée à venir ---------------------------------------------------
    base = rotation.predict_pregame_baseline(pg, tg, date, season, roster)
    if config.PREGAME_REALLOCATION and availability is not None and len(availability):
        # Réallocation après absence DÉCLARÉE (audit M5, étape 2) : la vacance
        # des membres de rotation déclarés absents est répartie sur les
        # présents. Les baselines des absents viennent de la même fonction.
        equipes = sorted({t for m in matchups for t in m})
        rot_soir = RA.rotation_avant(pg, date, season, equipes)
        autres = {p for t in equipes for p in rot_soir[t]} - set(roster["player_id"])
        dernier = (pg.sort_values("game_date").drop_duplicates("player_id", keep="last")
                   .set_index("player_id")["team_id"])
        sup = pd.DataFrame({"player_id": sorted(autres)})
        sup["team_id"] = sup["player_id"].map(dernier)
        base_sup = (rotation.predict_pregame_baseline(pg, tg, date, season, sup)
                    if len(sup) else base.iloc[0:0])
        toutes = pd.concat([base, base_sup], ignore_index=True)
        bonus = RA.bonus_pregame(
            rot_soir, toutes.set_index("player_id")["baseline_minutes"].to_dict(),
            base.set_index("player_id")["team_id"].to_dict(), availability,
            {p: arch.get(p, defaut) for p in toutes["player_id"]},
            config.PREGAME_REALLOC_ALPHA, config.PREGAME_REALLOC_BETA,
            config.PREGAME_REALLOC_MODE)
        base = base.assign(baseline_minutes=base["baseline_minutes"]
                           + base["player_id"].map(bonus).fillna(0.0))
    base = rotation.predict_pregame_sigma(pg, tg, date, season, base)
    pace_soir = P.predict_pregame_pace(tg, date, season, matchups)
    rates_soir = R.predict_pregame_rates(hist, tg, date, season, roster)

    soir = base.merge(rates_soir.drop(columns=["team_game_idx"]),
                      on=["player_id", "team_id"])
    soir = soir.merge(pace_soir[["team_id", "opp_team_id", "pace_prevu"]],
                      on="team_id")
    if soir.empty:
        return soir
    soir["game_id"] = [pregame_game_id(date, t, o)
                       for t, o in zip(soir["team_id"], soir["opp_team_id"])]
    soir["game_date"] = date
    soir["archetype"] = [arch.get(p, defaut) for p in soir["player_id"]]

    return _simulate_dd(soir, disp, corr, availability, n_sims, seed)
