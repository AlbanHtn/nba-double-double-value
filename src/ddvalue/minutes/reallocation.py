"""Réallocation des minutes après absence : qui absorbe le temps de jeu libéré.

POURQUOI CE MODULE REMPLACE `elasticity`. La v0 cherchait, pour chaque joueur,
LE coéquipier dont l'absence faisait le plus monter ses minutes — un argmax sur
les données qui servaient aussi à estimer. Elle appliquait +4,68 min pour un
surcroît réel de +0,85 et a été désactivée (`MINUTES_APPLY_ELASTICITY`).

L'erreur était conceptuelle autant que statistique : « un titulaire manque, qui
prend ses minutes » est une redistribution **un-vers-plusieurs**, jamais une
relation par paire. Ce module la modélise comme telle, et la formulation
supprime la sélection au lieu de la corriger après coup.

LE PRINCIPE. Les minutes d'une équipe sont conservées : 240 par match (5
joueurs × 48). Une absence libère une vacance qui DOIT être absorbée par les
présents.

    V         = somme des baselines des absents
    V_exces   = V − vacance habituelle de l'équipe
    part_i    ∝ baseline_i × (1 + beta × affinite_i)
    minutes_i = baseline_i + alpha × part_i × V_exces

**C'est l'EXCÈS de vacance qui compte, pas la vacance brute.** Un effectif NBA
compte 15 à 18 joueurs et 9 ou 10 jouent chaque soir : il y a donc toujours
60 minutes et plus de « vacance » au sens brut, qui n'est que la profondeur
normale de la rotation. Elle est déjà entièrement contenue dans les baselines.

Ignorer cette distinction a été mesuré : avec la vacance brute, l'ajustement
par moindres carrés renvoyait alpha = 0,010, c'est-à-dire « ne redistribue
rien » — la bonne réponse à la mauvaise question. Ramenée à l'excès sur la
normale de l'équipe, la quantité redevient informative, et elle peut être
NÉGATIVE : un soir où l'effectif est plus complet que d'habitude, les minutes
des remplaçants baissent, ce que le modèle doit prédire aussi.

`affinite_i` est la fraction de la vacance provenant de joueurs du même
archétype que i : un pivot absorbe les minutes d'un pivot, pas celles d'un
meneur.

POURQUOI alpha < 1. La baseline d'un joueur est calculée sur les matchs qu'il a
joués — lesquels incluent déjà des soirs où des coéquipiers manquaient. Une
partie de l'effet d'absence est donc DÉJÀ dans la baseline. Ajouter V en entier
double-compterait. `alpha` mesure la part qui reste à ajouter.

`alpha` et `beta` sont estimés sur les saisons ANTÉRIEURES par moindres carrés,
jamais ajustés sur la saison de test.

CE QUE LE MODULE MESURE, sur 2025-26 : quand un titulaire du même poste manque,
le surcroît réel de minutes vaut +2,05 min en moyenne (médiane +2,0, q90
+11,5), et la baseline glissante seule le rate de 2,20 min de façon
systématique — alors qu'elle est non biaisée (−0,30 min) sur l'ensemble de la
saison. À 3,94 pt de P(DD) par minute, c'est 8,7 pt laissés sur la table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config


def infer_rosters(games: pd.DataFrame, window: int = None) -> pd.DataFrame:
    """Effectif présumé de chaque équipe à chaque match, et qui y manque.

    Un joueur est réputé faire partie de l'effectif s'il a joué au moins un des
    `window` matchs PRÉCÉDENTS de son équipe. Aucun regard vers l'avant : à
    l'inférence réelle, l'effectif viendra du rapport d'absence, mais il faut
    bien une définition rétrospective pour valider le mécanisme sur historique.

    Renvoie une ligne par (game_id, team_id, player_id) avec `present`.
    """
    rot = rotation_membres(games, window)
    joues = games[games["minutes"] > 0][["game_id", "team_id", "player_id"]]
    joues = joues.assign(_joue=True)
    eff = rot.merge(joues, on=["game_id", "team_id", "player_id"], how="outer")
    # Un joueur hors rotation qui joue quand même entre dans l'effectif ; un
    # joueur de rotation qui ne joue pas en est l'absent.
    eff = eff[eff["game_id"].isin(set(rot["game_id"]))]
    eff["present"] = eff["_joue"].fillna(False).astype(bool)
    return eff[["game_id", "team_id", "player_id", "present"]].reset_index(drop=True)


def rotation_membres(games: pd.DataFrame, window: int | None = None,
                     taux_min: float | None = None) -> pd.DataFrame:
    """Qui appartient à la rotation d'une équipe à chaque match.

    Extrait pour être partagé : la définition doit être IDENTIQUE que l'absence
    soit déduite du box score ou déclarée par le rapport. Sans ce partage, le
    rapport officiel fait entrer les blessés de longue durée dans la vacance —
    mesuré sur le 12 avril, la vacance médiane passe de 93,6 à 202,9 minutes
    alors que ces joueurs ne libèrent rien : ils ne jouaient déjà plus.

    Renvoie (game_id, team_id, player_id) pour les seuls membres de rotation.

    Fenêtre comptée DANS la saison (`season`, si la colonne existe) : team_id
    est stable d'une saison à l'autre, les rosters non. Corrigé le 04/10/2026 :
    les 10 premiers matchs d'une saison voyaient la rotation de la fin de la
    précédente, joueurs partis compris.
    """
    window = config.REALLOC_ROSTER_WINDOW if window is None else window
    taux_min = config.REALLOC_MIN_PLAY_RATE if taux_min is None else taux_min
    g = games[games["minutes"] > 0].copy()
    if "season" not in g.columns:
        g["season"] = ""
    cal = (g[["team_id", "season", "game_id", "game_date"]].drop_duplicates()
           .sort_values(["team_id", "season", "game_date"]))
    cal["idx"] = cal.groupby(["team_id", "season"]).cumcount()
    g = g.merge(cal[["team_id", "season", "game_id", "idx"]],
                on=["team_id", "season", "game_id"])

    lignes = []
    for (tid, _saison), sub in g.groupby(["team_id", "season"]):
        par_idx = sub.groupby("idx")["player_id"].apply(set).to_dict()
        gid = sub.drop_duplicates("idx").set_index("idx")["game_id"].to_dict()
        indices = sorted(par_idx)
        for i in indices:
            recents = [j for j in indices if i - window <= j < i]
            if not recents:
                continue
            compte: dict = {}
            for j in recents:
                for p in par_idx[j]:
                    compte[p] = compte.get(p, 0) + 1
            seuil = taux_min * len(recents)
            for p in (p for p, c in compte.items() if c >= seuil):
                lignes.append({"game_id": gid[i], "team_id": tid,
                               "player_id": p})
    return pd.DataFrame(lignes)


def rosters_from_availability(games: pd.DataFrame, availability: pd.DataFrame,
                              statuts_absents: tuple[str, ...] | None = None
                              ) -> pd.DataFrame:
    """Effectif construit sur les absences DÉCLARÉES, pas déduites du box score.

    Pourquoi c'est différent, et pourquoi ça devrait être mieux. `infer_rosters`
    lit « absent » partout où un joueur de la rotation ne figure pas au box
    score : ça mélange une entorse, un repos de back-to-back, un DNP-coach et
    un transfert. Le rapport officiel distingue, et c'est exactement
    l'information qui manquait — un joueur au repos ne libère pas les mêmes
    minutes qu'un joueur blessé, parce que l'entraîneur l'a anticipé.

    Un joueur est réputé ABSENT s'il est déclaré dans `statuts_absents` ET
    qu'il n'apparaît pas au box score. Un joueur déclaré DOUBTFUL qui a
    finalement joué est donc présent : le rapport annonce, le box score
    tranche.

    **Le filtre de rotation s'applique aussi aux absents déclarés**, et ce
    n'est pas un détail. Le rapport liste les blessés de longue durée, qui ne
    libèrent aucune minute puisqu'ils ne jouaient déjà plus. Sans ce filtre,
    mesuré sur le 12 avril : vacance médiane de **202,9 min** contre 93,6 pour
    l'effectif déduit — le rapport brut est donc PIRE que la déduction. C'est
    le même piège que celui corrigé côté déduction, à ceci près qu'il est
    contre-intuitif ici : on attend d'une source officielle qu'elle soit plus
    propre qu'une heuristique.

    L'effectif retenu est l'union des joueurs ayant joué et des joueurs
    déclarés absents QUI ÉTAIENT DANS LA ROTATION. On n'invente aucun joueur :
    quelqu'un que le rapport ne mentionne pas et qui n'a pas joué reste hors
    effectif, faute de savoir s'il était disponible.

    ATTENTION — cette fonction ne peut PAS être calibrée tant qu'on n'a pas
    plusieurs semaines de rapports collectés. Un seul jour ne permet pas
    d'estimer alpha et beta. Cf. `docs/PROTOCOLE_SAISON.md` §2.
    """
    statuts_absents = (config.REALLOC_STATUTS_ABSENTS if statuts_absents is None
                       else statuts_absents)
    joues = games[games["minutes"] > 0][
        ["game_id", "team_id", "player_id", "game_date"]].copy()
    joues["present"] = True

    av = availability.dropna(subset=["player_id"]).copy()
    if "captured_at" in av.columns:
        av = av.sort_values("captured_at")
    av = av.drop_duplicates(["game_date", "player_id"], keep="last")
    av = av[av["status"].isin(statuts_absents)]
    if av.empty:
        return joues[["game_id", "team_id", "player_id", "present"]]

    # L'équipe d'un joueur déclaré absent se lit dans son historique récent :
    # le rapport donne un trigramme, pas le team_id de nba_api.
    dernier_club = (games.sort_values("game_date")
                    .drop_duplicates("player_id", keep="last")
                    .set_index("player_id")["team_id"])
    matchs = games[["game_id", "team_id", "game_date"]].drop_duplicates()

    av = av.assign(player_id=av["player_id"].astype("int64"))
    av["team_id"] = av["player_id"].map(dernier_club)
    av = av.dropna(subset=["team_id"])
    av["team_id"] = av["team_id"].astype(joues["team_id"].dtype)
    av = av.merge(matchs, on=["team_id", "game_date"], how="inner")

    deja = set(zip(joues["game_id"], joues["player_id"]))
    av = av[[(g, p) not in deja for g, p in zip(av["game_id"], av["player_id"])]]

    # Filtre de rotation — cf. docstring. Un blessé de longue durée est déclaré
    # OUT tous les soirs sans libérer une seule minute.
    rot = rotation_membres(games)
    membres = set(zip(rot["game_id"], rot["player_id"]))
    av = av[[(g, p) in membres for g, p in zip(av["game_id"], av["player_id"])]]
    av["present"] = False

    cols = ["game_id", "team_id", "player_id", "present"]
    return pd.concat([joues[cols], av[cols]], ignore_index=True)


def rotation_avant(games: pd.DataFrame, date: pd.Timestamp, season: str,
                   team_ids, window: int | None = None,
                   taux_min: float | None = None) -> dict:
    """Rotation de chaque équipe AVANT un match sans box score (soirée à venir).

    Même définition que `rotation_membres` : joueurs ayant joué au moins
    `taux_min` des `window` derniers matchs de l'équipe, dans la saison en
    cours, strictement avant `date`. Renvoie {team_id: set(player_id)}.
    """
    window = config.REALLOC_ROSTER_WINDOW if window is None else window
    taux_min = config.REALLOC_MIN_PLAY_RATE if taux_min is None else taux_min
    g = games[(games["season"] == season) & (games["game_date"] < pd.Timestamp(date))
              & (games["minutes"] > 0)]
    out = {}
    for tid in team_ids:
        sub = g[g["team_id"] == tid]
        recents = (sub[["game_id", "game_date"]].drop_duplicates()
                   .sort_values("game_date").tail(window)["game_id"])
        if len(recents) == 0:
            out[tid] = set()
            continue
        compte = sub[sub["game_id"].isin(set(recents))]["player_id"].value_counts()
        out[tid] = set(compte[compte >= taux_min * len(recents)].index)
    return out


def bonus_pregame(rotation_soir: dict, baselines: dict, equipe_de: dict,
                  availability: pd.DataFrame | None, archetype_of: dict,
                  alpha: float, beta: float, mode: str = "marge",
                  statuts_absents: tuple[str, ...] | None = None) -> dict:
    """Minutes ajoutées à chaque joueur présent d'une soirée à venir.

    Absents = membres de la rotation (`rotation_avant`) déclarés dans
    `statuts_absents` à la dernière version du rapport fournie. Présents = le
    reste de la rotation et les joueurs du roster (`equipe_de`). La
    répartition est celle d'`apply_reallocation`, avec une vacance de
    référence NULLE : avec des absences DÉCLARÉES filtrées par la rotation,
    une absence est un excès (un blessé de longue durée sort de la rotation
    après quelques matchs manqués, ce qui borne le double comptage avec les
    baselines). Choix fixé avant mesure (audit M5, étape 2, 04/10/2026).

    `baselines` : {player_id: minutes} pour la rotation et le roster.
    Renvoie {player_id: bonus} pour les présents (0 sans absent déclaré).
    """
    statuts_absents = (config.REALLOC_STATUTS_ABSENTS if statuts_absents is None
                       else statuts_absents)
    bonus = {p: 0.0 for p in equipe_de}
    if availability is None or len(availability) == 0:
        return bonus
    av = availability.dropna(subset=["player_id"]).copy()
    if "captured_at" in av.columns:
        av = av.sort_values("captured_at")
    av = av.drop_duplicates("player_id", keep="last")
    declares = set(av.loc[av["status"].isin(statuts_absents), "player_id"].astype("int64"))

    lignes = []
    for tid, membres in rotation_soir.items():
        equipe = set(membres) | {p for p, t in equipe_de.items() if t == tid}
        for p in equipe:
            if p not in baselines:
                continue
            absent = (p in membres) and (int(p) in declares)
            lignes.append({"game_id": f"soir-{tid}", "team_id": tid, "player_id": p,
                           "present": not absent, "baseline": float(baselines[p]),
                           "archetype": archetype_of.get(p, "?")})
    if not lignes:
        return bonus
    eff = apply_reallocation(pd.DataFrame(lignes), alpha, beta, mode)
    for r in eff[eff["present"]].itertuples():
        if r.player_id in bonus:
            bonus[r.player_id] = float(r.minutes_realloc - r.baseline)
    return bonus


def _parts(base: np.ndarray, meme_arch: np.ndarray, beta: float,
           mode: str = "marge") -> np.ndarray:
    """Répartition de la vacance entre les joueurs présents.

    Deux pondérations possibles, tranchées par ajustement sur le passé :

    - `baseline` : proportionnelle au temps de jeu habituel. Intuitive, mais
      physiquement fausse — un joueur déjà à 34 minutes n'a presque plus de
      marge, et lui attribuer la plus grosse part de la vacance revient à le
      pousser vers un plafond qu'il n'atteindra pas.
    - `marge` : proportionnelle à la MARGE disponible (plafond − baseline).
      C'est le remplaçant à 18 minutes qui peut absorber, pas le titulaire à 34.

    Dans les deux cas, le bonus d'affinité d'archétype s'applique par-dessus.
    """
    socle = (np.maximum(config.REALLOC_MINUTES_MAX - base, 0.0)
             if mode == "marge" else base)
    w = socle * (1.0 + beta * meme_arch)
    s = w.sum()
    return w / s if s > 0 else np.full_like(w, 1.0 / max(len(w), 1))


def normal_vacancy(effectif: pd.DataFrame) -> pd.DataFrame:
    """Vacance habituelle de chaque équipe, en expansion et décalée d'un match.

    Sans regard vers l'avant : la référence d'un match donné n'utilise que les
    matchs précédents de la même équipe. En début de saison, avant d'avoir une
    référence, l'excès est nul et le modèle ne fait rien — comportement voulu.
    """
    par_match = (effectif.groupby(["game_id", "team_id", "game_date"],
                                  as_index=False)
                 .apply(lambda g: pd.Series(
                     {"vacance": float(g.loc[~g["present"], "baseline"].sum())}),
                     include_groups=False)
                 .sort_values(["team_id", "game_date"]))
    par_match["vacance_normale"] = (
        par_match.groupby("team_id")["vacance"]
        .transform(lambda s: s.shift(1).expanding().mean()))
    return par_match


def apply_reallocation(effectif: pd.DataFrame, alpha: float, beta: float,
                       mode: str = "marge") -> pd.DataFrame:
    """Ajoute `minutes_realloc` à un effectif portant baseline et archétype.

    `effectif` : une ligne par (game_id, team_id, player_id) avec les colonnes
    `present`, `baseline`, `archetype`, et facultativement `vacance_normale`.
    Sans cette dernière, la référence est prise à zéro — c'est-à-dire qu'on
    redistribue la vacance brute, ce qui n'a de sens que sur des effectifs
    synthétiques où tous les joueurs listés jouent d'ordinaire.
    """
    a_ref = "vacance_normale" in effectif.columns
    out = []
    for (gid, tid), g in effectif.groupby(["game_id", "team_id"], sort=False):
        pres = g["present"].to_numpy()
        base = g["baseline"].to_numpy(dtype=float)
        arch = g["archetype"].to_numpy()
        V = float(base[~pres].sum())
        ref = float(g["vacance_normale"].iloc[0]) if a_ref else 0.0
        if not np.isfinite(ref):
            ref = V                      # pas encore de référence -> excès nul
        V_ex = V - ref

        ajout = np.zeros(len(g))
        if pres.any() and abs(V_ex) > 1e-9:
            # part de la vacance provenant du même archétype que chaque présent
            vac_par_arch = {}
            for a, b in zip(arch[~pres], base[~pres]):
                vac_par_arch[a] = vac_par_arch.get(a, 0.0) + b
            denom = V if V > 0 else 1.0
            affinite = np.array([vac_par_arch.get(a, 0.0) / denom
                                 for a in arch[pres]])
            parts = _parts(base[pres], affinite, beta, mode)
            ajout[pres] = alpha * parts * V_ex

        r = g.copy()
        r["vacance"] = V
        r["vacance_exces"] = V_ex
        r["minutes_realloc"] = np.clip(base + ajout, 0.0,
                                       config.REALLOC_MINUTES_MAX)
        out.append(r)
    return pd.concat(out, ignore_index=True) if out else effectif


def fit_alpha_beta(effectif_passe: pd.DataFrame) -> tuple[float, float, str]:
    """Estime alpha et beta par moindres carrés sur un échantillon PASSÉ.

    `beta` est balayé sur une grille courte et `alpha` résolu analytiquement à
    chaque pas — ce n'est pas de l'optimisation d'hyperparamètre sur des
    données de test, c'est l'ajustement d'un modèle à deux paramètres sur ses
    données d'entraînement. La grille reste volontairement grossière : un
    optimum au centième sur du basket serait du bruit.
    """
    joues = effectif_passe[effectif_passe["present"]].copy()
    if joues.empty:
        return config.REALLOC_ALPHA_DEFAUT, config.REALLOC_BETA_DEFAUT, "marge"

    a_ref = "vacance_normale" in effectif_passe.columns
    meilleur = (np.inf, config.REALLOC_ALPHA_DEFAUT, config.REALLOC_BETA_DEFAUT, "marge")
    for mode in ("marge", "baseline"):
      for beta in config.REALLOC_BETA_GRID:
        terme = np.zeros(len(joues))
        pos = 0
        for _, g in effectif_passe.groupby(["game_id", "team_id"], sort=False):
            pres = g["present"].to_numpy()
            if not pres.any():
                continue
            base = g["baseline"].to_numpy(dtype=float)
            arch = g["archetype"].to_numpy()
            V = float(base[~pres].sum())
            ref = float(g["vacance_normale"].iloc[0]) if a_ref else 0.0
            if not np.isfinite(ref):
                ref = V
            V_ex = V - ref
            n = int(pres.sum())
            if abs(V_ex) > 1e-9:
                vpa = {}
                for a, b in zip(arch[~pres], base[~pres]):
                    vpa[a] = vpa.get(a, 0.0) + b
                den = V if V > 0 else 1.0
                aff = np.array([vpa.get(a, 0.0) / den for a in arch[pres]])
                terme[pos:pos + n] = _parts(base[pres], aff, beta, mode) * V_ex
            pos += n

        resid = (joues["minutes"].to_numpy(dtype=float)
                 - joues["baseline"].to_numpy(dtype=float))
        den = float((terme ** 2).sum())
        alpha = float((terme * resid).sum() / den) if den > 0 else 0.0
        alpha = float(np.clip(alpha, 0.0, 2.0))
        sse = float(((resid - alpha * terme) ** 2).sum())
        if sse < meilleur[0]:
            meilleur = (sse, alpha, beta, mode)
    return meilleur[1], meilleur[2], meilleur[3]
