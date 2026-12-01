"""Base de référence historique : stats et DD% d'un joueur ramenés à X minutes.

COUCHE DE DIAGNOSTIC, PAS DE DÉCISION (DECISIONS 2026-10-11). Comparer le
P(DD | joue) de l'algo à l'historique du joueur sert à repérer un cas à
auditer (règle 3), jamais à retenir ou écarter un pari
(`PRE_REGISTRATION_NBA.md` §6). Rien ici n'est lu par le pipeline.

Données : `config.REFERENCE_DB_PATH` (table `player_game`, saisons
`config.REFERENCE_SEASONS`), séparée de la base de production.

Quatre références, à ne pas confondre :
- stats @ X min : taux par minute × X. Suppose un rôle constant : un soir où un
  coéquipier clé manque, la base SOUS-ESTIME le joueur (c'est l'edge visé) ;
- DD% fenêtre : DD% des matchs à minutes RÉALISÉES dans X ± fenêtre ;
- DD% logit : P(DD | minutes réalisées) par régression logistique ;
- DD% distrib : DD% des matchs pondérés par N(X, σ), la distribution de
  minutes de l'algo — la seule COMPARABLE à P(DD | joue). Fenêtre et logit
  conditionnent sur les minutes RÉALISÉES : non comparables directement. Biais
  attendu vers le haut EN MOYENNE (les soirs de fautes ou d'écart au score,
  où le DD est rare, sortent de la fenêtre) — raisonné, non mesuré, et pas
  vrai joueur par joueur (Jokić 2024-25 : fenêtre 75,6 % < distrib 82,4 %).
Le DD% ne se met jamais à l'échelle linéairement avec les minutes (effet de
seuil) : seules la fenêtre, le logit et la pondération par distribution le
lient aux minutes.

Deux définitions du DD : `dd` (PTS/REB/AST, celle du modèle) et `dd_off`
(officielle, avec STL et BLK — celle du règlement Winamax, DECISIONS
2026-10-11).

Adapté de `nba_gamelogs.py` fourni par l'auteur (logique `project` conservée).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import special, stats

from .. import config
from ..ingest.availability import normaliser_nom

STATS = ("pts", "reb", "ast")


def drapeaux_dd(gl: pd.DataFrame) -> pd.DataFrame:
    """Ajoute `dd` (PTS/REB/AST) et `dd_off` (avec STL et BLK) ; garde MIN > 0."""
    d = gl[gl["minutes"] > 0].copy()
    s = config.DD_THRESHOLD
    d["dd"] = ((d[list(STATS)] >= s).sum(axis=1) >= 2).astype(int)
    d["dd_off"] = ((d[list(STATS) + ["stl", "blk"]] >= s).sum(axis=1) >= 2).astype(int)
    return d


def resume_saisons(gl: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par joueur-saison : moyennes, per-36, DD% des deux définitions."""
    d = drapeaux_dd(gl)
    g = d.groupby(["season", "player_id"])
    s = g.agg(player_name=("player_name", "last"), gp=("game_id", "size"),
              minutes=("minutes", "mean"),
              **{st: (st, "mean") for st in STATS},
              dd_pct=("dd", "mean"), dd_off_pct=("dd_off", "mean"),
              _min=("minutes", "sum"),
              **{f"_{st}": (st, "sum") for st in STATS}).reset_index()
    for st in STATS:
        s[f"{st}_p36"] = 36 * s[f"_{st}"] / s["_min"]
    return s.drop(columns=[c for c in s if c.startswith("_")])


def tableau_joueurs(gl: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par joueur et par bloc (saison, type) pour la page de lecture :
    moyennes, nombre de DD et de TD officiels (avec STL et BLK), dernière
    équipe. La présaison forme un bloc à part (« 2026-27 PRE ») : jamais
    mélangée à la saison régulière de la même année."""
    d = drapeaux_dd(gl)
    d["season"] = d["season"].where(d["season_type"] == "RS",
                                    d["season"] + " " + d["season_type"])
    cats = list(STATS) + ["stl", "blk"]
    d["td"] = ((d[cats] >= config.DD_THRESHOLD).sum(axis=1) >= 3).astype(int)
    s = resume_saisons(d)
    agg = (d.sort_values("game_date").groupby(["season", "player_id"])
           .agg(stl=("stl", "mean"), blk=("blk", "mean"), dd=("dd_off", "sum"),
                td=("td", "sum"), team_abbr=("team_abbr", "last"))
           .reset_index())
    return s.merge(agg, on=["season", "player_id"]).rename(columns={"season": "bloc"})


def _logit_dd(x: np.ndarray, y: np.ndarray, w: np.ndarray, at: float) -> float | None:
    """P(DD | minutes) par régression logistique pondérée (Newton, ridge 1e-3).
    None si moins de 3 succès ou 3 échecs."""
    if y.sum() < 3 or (1 - y).sum() < 3:
        return None
    X = np.column_stack([np.ones_like(x), (x - 30) / 10])
    b = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (w * p * (1 - p))[:, None]) + 1e-3 * np.eye(2)
        step = np.linalg.solve(H, X.T @ (w * (y - p)) - 1e-3 * b)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return float(1 / (1 + np.exp(-(b[0] + b[1] * (at - 30) / 10))))


def _bloc(d: pd.DataFrame, minutes: float, window: float, sigma: float | None) -> dict:
    w = d["w"].to_numpy(float)
    mins = d["minutes"].to_numpy(float)
    out = {"gp": len(d), "min_moy": float((w * mins).sum() / w.sum())}
    for st in STATS:
        out[f"{st}@min"] = float((w * d[st]).sum() / (w * mins).sum() * minutes)
    near = (np.abs(mins - minutes) <= window)
    out["n_fenetre"] = int(near.sum())
    for col, suf in (("dd", ""), ("dd_off", "_off")):
        y = d[col].to_numpy(float)
        out[f"dd_saison{suf}"] = float((w * y).sum() / w.sum())
        out[f"dd_fenetre{suf}"] = (float((w[near] * y[near]).sum() / w[near].sum())
                                   if near.any() else np.nan)
        lg = _logit_dd(mins, y, w, minutes)
        out[f"dd_logit{suf}"] = lg if lg is not None else np.nan
        if sigma:
            k = w * np.exp(-0.5 * ((mins - minutes) / sigma) ** 2)
            out[f"dd_distrib{suf}"] = float((k * y).sum() / k.sum()) if k.sum() > 0 else np.nan
    return out


def trouver_joueur(gl: pd.DataFrame, joueur) -> tuple[int, str]:
    """player_id (exact) ou sous-chaîne de nom normalisée ; ambiguïté = erreur."""
    if str(joueur).strip().isdigit():
        pid = int(joueur)
        noms = gl.loc[gl["player_id"] == pid, "player_name"]
        if noms.empty:
            raise ValueError(f"aucun joueur avec player_id={pid}.")
        return pid, str(noms.iloc[-1])
    cle = normaliser_nom(str(joueur))
    cand = (gl[["player_id", "player_name"]].drop_duplicates("player_id"))
    m = cand[[cle in normaliser_nom(n) for n in cand["player_name"]]]
    if len(m) != 1:
        raise ValueError(f"joueur ambigu ou introuvable pour « {joueur} » : "
                         f"{list(m['player_name'])[:10]}")
    return int(m.iloc[0]["player_id"]), str(m.iloc[0]["player_name"])


def projeter(gl: pd.DataFrame, joueur, minutes: float, saison: str,
             window: float | None = None, prior: int | None = None,
             decay: float | None = None, sigma: float | None = None
             ) -> tuple[str, pd.DataFrame, list[str]]:
    """Stats et DD% du joueur à `minutes`, une ligne par saison (`saison` et
    les `prior` précédentes de `config.REFERENCE_SEASONS`) et une ligne
    pondérée (saison = 1, N−1 = decay, N−2 = decay²…). `sigma` : écart-type
    des minutes de l'algo, pour la colonne comparable `dd_distrib`."""
    window = config.REFERENCE_WINDOW_MIN if window is None else window
    prior = config.REFERENCE_PRIOR_SEASONS if prior is None else prior
    decay = config.REFERENCE_DECAY if decay is None else decay
    ordre = list(config.REFERENCE_SEASONS)
    if saison not in ordre:
        raise ValueError(f"saison {saison} absente de REFERENCE_SEASONS.")
    i = ordre.index(saison)
    retenues = ordre[max(0, i - prior): i + 1]
    pid, nom = trouver_joueur(gl[gl["season"].isin(retenues)], joueur)
    d = drapeaux_dd(gl[(gl["player_id"] == pid) & gl["season"].isin(retenues)])
    if d.empty:
        raise ValueError(f"aucun match de {nom} sur {retenues}.")

    lignes = {}
    for s, x in d.groupby("season"):
        lignes[s] = _bloc(x.assign(w=1.0), minutes, window, sigma)
    d = d.assign(w=[decay ** (i - ordre.index(s)) for s in d["season"]])
    lignes["PONDÉRÉ"] = _bloc(d, minutes, window, sigma)
    tab = pd.DataFrame(lignes).T

    alertes = []
    lo, hi = d["minutes"].quantile([0.1, 0.9])
    if not lo <= minutes <= hi:
        alertes.append(f"{minutes:g} min hors de la plage habituelle du joueur "
                       f"({lo:.0f}–{hi:.0f}) : extrapolation.")
    if tab.loc["PONDÉRÉ", "n_fenetre"] < config.REFERENCE_MIN_FENETRE:
        alertes.append(f"moins de {config.REFERENCE_MIN_FENETRE} matchs dans la fenêtre "
                       "de minutes : fenêtre peu fiable, voir logit et distrib.")
    alertes.append("stats @ X min supposent un rôle constant : un soir où un coéquipier "
                   "clé manque, la base sous-estime le joueur (edge informationnel).")
    return nom, tab, alertes


# ----------------------------------------------------------------------------- soirée
def proba_algo(liste: pd.DataFrame) -> pd.Series:
    """P(DD | joue) de la liste : `p_dd_joue`, sinon `p_dd / p_joue` (listes
    antérieures au 03/10/2026, ou base pas encore migrée), sinon `p_dd`."""
    p = liste["p_dd"].astype(float)
    if "p_joue" in liste.columns:
        pj = liste["p_joue"].astype(float)
        p = (p / pj).where(pj > 0, p)
    if "p_dd_joue" in liste.columns:
        p = liste["p_dd_joue"].astype(float).where(liste["p_dd_joue"].notna(), p)
    return p


def ref_joueur(h: pd.DataFrame, minutes: float, sigma: float, saison: str,
               ordre: list) -> dict:
    """Référence d'un joueur pour une soirée : saisons `saison` et précédentes
    (`REFERENCE_PRIOR_SEASONS`, poids `REFERENCE_DECAY`), noyau N(minutes, σ).
    `h` : ses matchs STRICTEMENT antérieurs à la soirée."""
    i = ordre.index(saison)
    retenues = ordre[max(0, i - config.REFERENCE_PRIOR_SEASONS): i + 1]
    d = drapeaux_dd(h[h["season"].isin(retenues)])
    if d.empty:
        return {"gp": 0}
    d = d.assign(w=[config.REFERENCE_DECAY ** (i - ordre.index(s)) for s in d["season"]])
    out = _bloc(d, minutes, config.REFERENCE_WINDOW_MIN, sigma)
    k = d["w"].to_numpy(float) * np.exp(-0.5 * ((d["minutes"].to_numpy(float) - minutes)
                                                 / sigma) ** 2)
    out["n_eff"] = float(k.sum() ** 2 / (k ** 2).sum()) if k.sum() > 0 else 0.0
    p = out.get("dd_distrib", np.nan)
    out["se"] = (float(np.sqrt(p * (1 - p) / out["n_eff"]))
                 if out["n_eff"] > 0 and np.isfinite(p) else np.nan)
    out["min_p10"], out["min_p90"] = (float(q) for q in d["minutes"].quantile([0.1, 0.9]))
    return out


def comparer_soiree(liste: pd.DataFrame, hist: pd.DataFrame, date, saison: str,
                    ordre: list, absents_par_equipe: dict | None = None) -> pd.DataFrame:
    """Une ligne par joueur de la liste : P(DD | joue) de l'algo face au DD%
    historique pondéré par N(minutes prévues, σ de l'algo). Écart signalé si
    |écart| > REFERENCE_Z_ECART × se et n_eff >= REFERENCE_MIN_NEFF, avec
    se = √(P_algo(1 − P_algo) / n_eff) : la fluctuation de l'historique SI
    l'algo a raison (hypothèse testée). L'erreur-type de la référence
    elle-même vaudrait 0 sur un historique sans aucun DD et signalerait tout.
    DIAGNOSTIC : un signal appelle un audit, jamais un pari en plus ou en moins.
    `hist` : historique toutes saisons ; tronqué ici à `< date` (aucune fuite)."""
    date = pd.Timestamp(date)
    hist = hist[pd.to_datetime(hist["game_date"]) < date]
    par_joueur = dict(tuple(hist.groupby("player_id")))
    absents_par_equipe = absents_par_equipe or {}
    p_algo = proba_algo(liste)
    lignes = []
    for (_, r), pa in zip(liste.iterrows(), p_algo):
        h = par_joueur.get(r["player_id"], hist.iloc[0:0])
        ref = ref_joueur(h, float(r["minutes_prevues"]), float(r["sigma_minutes"]),
                         saison, ordre)
        alertes = []
        if ref["gp"] == 0:
            alertes.append("aucun historique")
        else:
            if not ref["min_p10"] <= r["minutes_prevues"] <= ref["min_p90"]:
                alertes.append("minutes hors plage habituelle")
        abs_eq = sorted(absents_par_equipe.get(r["team_id"], set()) - {r.get("player_name")})
        if abs_eq:
            alertes.append("rotation déclarée absente ce soir (" + ", ".join(abs_eq)
                           + ") : rôle possiblement modifié, la base peut sous-estimer")
        refp = ref.get("dd_distrib", np.nan)
        ecart = pa - refp if np.isfinite(refp) else np.nan
        n_eff = ref.get("n_eff", 0.0)
        se = float(np.sqrt(pa * (1 - pa) / n_eff)) if n_eff > 0 else np.nan
        signal = bool(n_eff >= config.REFERENCE_MIN_NEFF and np.isfinite(ecart)
                      and abs(ecart) > config.REFERENCE_Z_ECART * se)
        lignes.append({
            "player_id": r["player_id"], "joueur": r.get("player_name"),
            "team_id": r["team_id"], "archetype": r.get("archetype"),
            "minutes": float(r["minutes_prevues"]), "sigma": float(r["sigma_minutes"]),
            "p_algo": float(pa), "p_ref": refp, "n_eff": ref.get("n_eff", 0.0),
            "se": se, "ecart": ecart, "signal": signal,
            "dd_fenetre": ref.get("dd_fenetre", np.nan),
            "dd_logit": ref.get("dd_logit", np.nan),
            "cote": r.get("cote_carte"), "alertes": " ; ".join(alertes)})
    return pd.DataFrame(lignes)


CATS_OFF = list(STATS) + ["stl", "blk"]


def p_dd_taux(taux_min, minutes: float) -> float:
    """P(DD officiel) à `minutes` si chaque catégorie suit Poisson(taux × minutes),
    catégories indépendantes : P(au moins 2 des 5 >= seuil). Respecte l'effet de
    seuil (le DD% n'est pas mis à l'échelle). Mesuré sur 11 saisons (DECISIONS
    2026-10-17, `run_reperage_eval.py`) : depuis les matchs à 8-22 min, biais
    −2,3 pt sur les matchs à >= 28 min — le logit, lui, extrapole à +22 pt."""
    q = stats.poisson.sf(config.DD_THRESHOLD - 1, np.asarray(taux_min, float) * minutes)
    p0 = np.prod(1 - q)
    p1 = sum(q[k] * np.prod(np.delete(1 - q, k)) for k in range(len(q)))
    return float(1 - p0 - p1)


def p_dd_taux_grille(taux: np.ndarray, minutes: np.ndarray) -> np.ndarray:
    """`p_dd_taux` vectorisé : `taux` (n, 5) par minute, `minutes` (n, k) ->
    P(DD officiel) (n, k). P(Poisson(mu) >= s) = gammainc(s, mu). Égalité avec
    `p_dd_taux` testée (`test_reference_synthetic.py` §11)."""
    mu = np.asarray(taux, float)[:, None, :] * np.clip(np.asarray(minutes, float), 0, None)[:, :, None]
    q = special.gammainc(config.DD_THRESHOLD, mu)
    p0 = np.prod(1 - q, axis=-1)
    p1 = np.zeros_like(p0)
    for k in range(q.shape[-1]):
        p1 += q[..., k] * np.prod(np.delete(1 - q, k, axis=-1), axis=-1)
    return 1 - p0 - p1


# Grille régulière de 31 points sur ±4,5 σ, poids normaux normalisés : erreur
# < 1e-5 jusqu'à σ = 10 min, là où Gauss-Hermite 15 nœuds atteint 2e-3
# (P(DD) raide en minutes ; mesuré le 19/10, test §11).
_Z = np.linspace(-4.5, 4.5, 31)
_W = stats.norm.pdf(_Z) / stats.norm.pdf(_Z).sum()


def p_dd_minutes_normales(taux: np.ndarray, m: np.ndarray, sigma) -> np.ndarray:
    """E[P(DD | M)] pour M ~ N(m, sigma), minutes négatives ramenées à 0
    (grille de 31 points). `sigma` nul = valeur ponctuelle."""
    m = np.asarray(m, float)
    sig = np.broadcast_to(np.asarray(sigma, float), m.shape)
    grille = m[:, None] + sig[:, None] * _Z[None, :]
    return p_dd_taux_grille(taux, grille) @ _W


GRILLE_RECALIBRATION = np.linspace(0, 1, 21)


def table_isotonique(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Régression isotonique croissante de y sur p (pool adjacent violators),
    lue aux 21 points de `GRILLE_RECALIBRATION` : table de recalibration de la
    cote seuil (DECISIONS 2026-10-19). Hors des p observés, valeur du bord."""
    o = np.argsort(np.asarray(p, float), kind="stable")
    xs, ys = np.asarray(p, float)[o], np.asarray(y, float)[o]
    val, poids, fin = [], [], []
    for i, v in enumerate(ys):
        val.append(v)
        poids.append(1.0)
        fin.append(i)
        while len(val) > 1 and val[-2] > val[-1]:
            v2, w2 = val.pop(), poids.pop()
            fin.pop()
            val[-1] = (val[-1] * poids[-1] + v2 * w2) / (poids[-1] + w2)
            poids[-1] += w2
            fin[-1] = i
    f, deb = np.empty(len(xs)), 0
    for v, e in zip(val, fin):
        f[deb:e + 1] = v
        deb = e + 1
    return np.interp(GRILLE_RECALIBRATION, xs, f)


def recalibrer(p, table) -> np.ndarray:
    """Applique une table de `table_isotonique` (interpolation linéaire)."""
    return np.interp(np.asarray(p, float), GRILLE_RECALIBRATION, np.asarray(table, float))


def deuxieme_stat(d: pd.DataFrame) -> pd.Series:
    """2e meilleure des cinq catégories officielles : DD si et seulement si >= 10."""
    v = np.sort(d[CATS_OFF].to_numpy(), axis=1)
    return pd.Series(v[:, -2], index=d.index)


def historique_avant(gl: pd.DataFrame, ordre: list[str], fenetres,
                     saisons_prec: int | None = None) -> pd.DataFrame:
    """Pour chaque match de saison régulière, ce que l'onglet « À suivre »
    aurait vu LA VEILLE (strictement avant le match) : sommes des cinq
    catégories, des minutes et des DD sur la période (saison du match et les
    `saisons_prec` précédentes de `ordre`), et sur les N derniers matchs de la
    période pour chaque N de `fenetres`. Mêmes définitions que `reperage`
    (vérifié par test). Sert au backtest de la cote seuil (DECISIONS
    2026-10-19). Colonnes : `n_per`, `min_per`, `dd_per`, `<cat>_per`, puis
    par N : `n_wN`, `min_wN`, `<cat>_wN` ; plus les ISSUES du match : `y` (DD
    officiel), `minutes` et `obs_<cat>` — à ne jamais utiliser comme entrée."""
    saisons_prec = config.REPERAGE_SAISONS_PRECEDENTES if saisons_prec is None else saisons_prec
    rang = {sa: i for i, sa in enumerate(ordre)}
    d = drapeaux_dd(gl[gl["season_type"] == "RS"]).sort_values(["player_id", "game_date", "game_id"])
    d = d.reset_index(drop=True)
    cats = CATS_OFF
    out = {k: np.zeros(len(d)) for k in ["n_per", "min_per", "dd_per"] + [f"{c}_per" for c in cats]}
    for n in fenetres:
        for k in [f"n_w{n}", f"min_w{n}"] + [f"{c}_w{n}" for c in cats]:
            out[k] = np.zeros(len(d))
    for _, idx in d.groupby("player_id").indices.items():
        g = d.iloc[idx]
        si = g["season"].map(rang).to_numpy()
        X = np.column_stack([g[cats].to_numpy(float), g["minutes"].to_numpy(float),
                             g["dd_off"].to_numpy(float)])
        C = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X, axis=0)])
        t = np.arange(len(g))
        debut = np.searchsorted(si, si - saisons_prec, side="left")
        per = C[t] - C[debut]
        out["n_per"][idx] = t - debut
        out["min_per"][idx] = per[:, len(cats)]
        out["dd_per"][idx] = per[:, len(cats) + 1]
        for j, c in enumerate(cats):
            out[f"{c}_per"][idx] = per[:, j]
        for n in fenetres:
            w = np.maximum(debut, t - n)
            fen = C[t] - C[w]
            out[f"n_w{n}"][idx] = t - w
            out[f"min_w{n}"][idx] = fen[:, len(cats)]
            for j, c in enumerate(cats):
                out[f"{c}_w{n}"][idx] = fen[:, j]
    res = d[["season", "player_id", "game_id", "game_date", "minutes"]].copy()
    for k, v in out.items():
        res[k] = v
    res["y"] = d["dd_off"].to_numpy()
    for c in cats:
        res[f"obs_{c}"] = d[c].to_numpy(float)
    return res


def ajuster_seuil(m_per, m_w, taux_per, taux_w, minutes, stats) -> dict:
    """Paramètres de la cote seuil pour une fenêtre (méthode V4, DECISIONS
    2026-10-20), estimés par moindres carrés sur des matchs d'entraînement :
    - minutes du match ~ b0 + b1 · minutes de la fenêtre + b2 · minutes de la
      période ; `sigma` = écart-type des résidus ;
    - par catégorie, stat du match ~ minutes du match × (c1 · taux de la
      fenêtre + c2 · taux de la période), sans constante.
    Les poids disent ce que la fenêtre prédit vraiment : sur un seul match,
    elle doit peser peu."""
    m_per, m_w, minutes = (np.asarray(a, float) for a in (m_per, m_w, minutes))
    X = np.column_stack([np.ones_like(m_w), m_w, m_per])
    b = np.linalg.lstsq(X, minutes, rcond=None)[0]
    sigma = float(np.std(minutes - X @ b))
    taux_per, taux_w, stats = (np.asarray(a, float) for a in (taux_per, taux_w, stats))
    c = []
    for k in range(taux_per.shape[1]):
        Xc = np.column_stack([minutes * taux_w[:, k], minutes * taux_per[:, k]])
        c.append(tuple(float(v) for v in np.linalg.lstsq(Xc, stats[:, k], rcond=None)[0]))
    return {"minutes": tuple(float(v) for v in b), "sigma": sigma, "taux": tuple(c)}


def p_seuil_brute(params: dict, m_per, m_w, taux_per, taux_w) -> np.ndarray:
    """P(DD | joue) avant recalibration (V4) : minutes ~ N(b0 + b1·m_w + b2·m_per,
    sigma), taux par catégorie c1·taux_w + c2·taux_per (bornés à 0)."""
    b0, b1, b2 = params["minutes"]
    m = b0 + b1 * np.asarray(m_w, float) + b2 * np.asarray(m_per, float)
    c = np.asarray(params["taux"], float)
    taux = np.clip(c[:, 0] * np.asarray(taux_w, float) + c[:, 1] * np.asarray(taux_per, float), 0, None)
    return p_dd_minutes_normales(taux, m, params["sigma"])


def reperage(gl: pd.DataFrame, courante: str, ordre: list[str], fenetre: int,
             avec_pre: bool, forcer=(), saisons_prec: int | None = None,
             m_hautes: float | None = None, m_pot: float | None = None,
             seuil: dict | None = None) -> pd.DataFrame:
    """Onglet « À suivre » de la page joueurs (lecture personnelle, DECISIONS
    2026-10-17). Une ligne par joueur vu dans la saison `courante` (présaison ou
    saison régulière, colonne `vu`), plus les joueurs de `forcer` (`vu` faux
    s'ils n'ont pas joué cette saison) :
    - potentiel, sur la saison régulière de `courante` et des `saisons_prec`
      précédentes de `ordre` : DD% des matchs à >= `m_hautes` min et
      P(DD | `m_pot` min) par les taux par minute (`p_dd_taux`, pas le logit :
      il n'extrapole pas vers les minutes jamais jouées) — production à la
      minute, durable, en supposant un rôle constant ;
    - opportunité : minutes des `fenetre` derniers matchs (saison régulière de
      la période, + présaison de `courante` si `avec_pre`) contre la moyenne des
      AUTRES matchs de saison régulière de la période ;
    - contexte : stats des mêmes matchs récents. À AFFICHER, JAMAIS À TRIER : la
      forme courte est du bruit en NBA (M1, DECISIONS 2026-10-04, +4,8 pt).
    - P(DD | joue) de la cote seuil (`p_seuil`, DECISIONS 2026-10-19 et
      2026-10-20) sur les `fenetre` derniers matchs de SAISON RÉGULIÈRE
      (indépendante de `avec_pre`) : `p_seuil_brute` puis la table isotonique,
      avec les paramètres mesurés pour cette fenêtre — `seuil` = {N: {minutes,
      sigma, taux, table, p_max}}, par défaut le profil de ligue.
      `seuil_calibre` faux si la fenêtre n'a pas de paramètres (non retenue
      par la mesure). NaN aussi si moins de 10 matchs sur la période ou de N
      dans la fenêtre, si la P brute dépasse `p_max` (`seuil_hors_zone`), ou
      si l'équipe actuelle (dernier match, présaison comprise) diffère de
      celle d'un des N matchs (`seuil_transfert`). `seuil_fen_passee` : la
      fenêtre contient des matchs d'une saison antérieure.
    DD officiel (avec STL et BLK)."""
    if seuil is None:
        seuil = config.REPERAGE_SEUIL or {}
    prm = seuil.get(fenetre)
    saisons_prec = config.REPERAGE_SAISONS_PRECEDENTES if saisons_prec is None else saisons_prec
    m_hautes = config.REPERAGE_MINUTES_HAUTES if m_hautes is None else m_hautes
    m_pot = config.REPERAGE_MINUTES_POTENTIEL if m_pot is None else m_pot
    i = ordre.index(courante)
    periode = set(ordre[max(0, i - saisons_prec): i + 1])
    d = drapeaux_dd(gl).sort_values("game_date")
    d["s2"] = deuxieme_stat(d)
    vus_saison = set(d.loc[d["season"] == courante, "player_id"])
    vus = vus_saison | set(forcer)
    rs = d[(d["season_type"] == "RS") & d["season"].isin(periode) & d["player_id"].isin(vus)]
    rec = rs
    if avec_pre:
        pre = d[(d["season_type"] != "RS") & (d["season"] == courante) & d["player_id"].isin(vus)]
        rec = pd.concat([rs, pre]).sort_values("game_date", kind="stable")
    rs_g, rec_g = dict(tuple(rs.groupby("player_id"))), dict(tuple(rec.groupby("player_id")))
    ident = d.groupby("player_id")[["player_name", "team_abbr"]].last()
    vide = d.iloc[:0]
    lignes = []
    for pid in sorted(vus & set(ident.index)):
        r, c = rs_g.get(pid, vide), rec_g.get(pid, vide).tail(fenetre)
        h = r[r["minutes"] >= m_hautes]
        base = r[~r["game_id"].isin(set(c["game_id"]))]
        tps = r["minutes"].sum()
        p_seuil, hors_zone, transfert, fen_passee = np.nan, False, False, False
        if prm is not None and len(r) >= 10 and len(r) >= fenetre:
            fw = r.tail(fenetre)
            taux_p = r[CATS_OFF].sum().to_numpy(float)[None, :] / tps
            taux_w = fw[CATS_OFF].sum().to_numpy(float)[None, :] / fw["minutes"].sum()
            brute = p_seuil_brute(prm, [r["minutes"].mean()], [fw["minutes"].mean()], taux_p, taux_w)
            hors_zone = bool(brute[0] >= prm["p_max"])
            transfert = bool((fw["team_abbr"] != ident.at[pid, "team_abbr"]).any())
            fen_passee = bool((fw["season"] != courante).any())
            if not (hors_zone or transfert):
                p_seuil = float(recalibrer(brute, prm["table"])[0])
        lignes.append({
            "player_id": pid, "vu": pid in vus_saison, "player_name": ident.at[pid, "player_name"],
            "team_abbr": ident.at[pid, "team_abbr"], "n_rs": len(r),
            "dd_pct": r["dd_off"].mean() if len(r) else np.nan,
            "n_hautes": len(h), "dd_hautes": int(h["dd_off"].sum()),
            "p_pot": p_dd_taux(r[CATS_OFF].sum().to_numpy(float) / tps, m_pot) if tps > 0 else np.nan,
            "n_rec": len(c), "min_rec": c["minutes"].mean() if len(c) else np.nan,
            "n_base": len(base), "min_base": base["minutes"].mean() if len(base) else np.nan,
            **{f"{k}_rec": c[k].mean() if len(c) else np.nan for k in ("pts", "reb", "ast", "s2")},
            "dd_rec": int(c["dd_off"].sum()),
            "dernier": c["game_date"].max() if len(c) else pd.NaT, "p_seuil": p_seuil,
            "seuil_hors_zone": hors_zone, "seuil_transfert": transfert, "seuil_fen_passee": fen_passee,
            "seuil_calibre": prm is not None})
    out = pd.DataFrame(lignes)
    out["delta_min"] = out["min_rec"] - out["min_base"]
    return out


def absents_rotation(prod: pd.DataFrame, avail: pd.DataFrame, date, saison: str) -> dict:
    """{team_abbr: [noms]} des membres de la rotation (`rotation_avant` de M5 :
    saison en cours, strictement avant `date`) dont la DERNIÈRE version du
    rapport d'absence du jour `date` porte un statut de
    `config.REALLOC_STATUTS_ABSENTS`. Lecture personnelle seulement."""
    from ..minutes.reallocation import rotation_avant
    av = avail[pd.to_datetime(avail["game_date"]) == pd.Timestamp(date)]
    av = av[av["player_id"].notna()].sort_values("captured_at").drop_duplicates("player_id", keep="last")
    declares = set(av.loc[av["status"].isin(config.REALLOC_STATUTS_ABSENTS), "player_id"].astype("int64"))
    g = prod[prod["season"] == saison]
    abbr = g.sort_values("game_date").groupby("team_id")["team_abbr"].last()
    noms = g.sort_values("game_date").groupby("player_id")["player_name"].last()
    rot = rotation_avant(g, pd.Timestamp(date), saison, list(abbr.index))
    return {abbr[t]: sorted(noms[p] for p in membres if int(p) in declares)
            for t, membres in rot.items() if any(int(p) in declares for p in membres)}
