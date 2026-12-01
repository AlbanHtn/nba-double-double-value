"""Expérience 0 — la dépendance pts/reb/ast est-elle exploitable ?

Question : le double-double est-il significativement plus probable que ce que
donnerait le produit des marginales, et cet écart survit-il au conditionnement
sur les minutes ?

Enjeu : si toute la dépendance passe par les minutes, alors modéliser
correctement l'incertitude sur les minutes suffit et le reste du modèle peut
rester simple. S'il reste un résiduel, il faut une copule.

Deux pièges traités explicitement :

1. Hétérogénéité entre joueurs. Poolé, le DD paraît très dépendant simplement
   parce que les bons joueurs sont bons partout. Les marginales sont donc
   estimées PAR JOUEUR-SAISON, et l'écart n'est mesuré qu'à l'intérieur.

2. Marginales mal calibrées. Un biais sur les marginales se propage dans le
   produit et se lit comme de la dépendance. La calibration des marginales est
   donc reportée AVANT le delta, et conditionne sa lecture.

Sorties : un dict de tables + un rapport texte.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from .. import config

CATS = list(config.CATEGORIES)
FLAG = {c: f"f_{c}" for c in CATS}
EPS = 1e-6


# ---------------------------------------------------------------------------
# 1. Agrégats joueur-saison et archétypes
# ---------------------------------------------------------------------------

def player_season_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["player_id", "season"], as_index=False).agg(
        player_name=("player_name", "first"),
        n_games=("game_id", "count"),
        minutes_mean=("minutes", "mean"),
        minutes_tot=("minutes", "sum"),
        pts_tot=("pts", "sum"), reb_tot=("reb", "sum"), ast_tot=("ast", "sum"),
        k_pts=("f_pts", "sum"), k_reb=("f_reb", "sum"), k_ast=("f_ast", "sum"),
        k_dd=("f_dd", "sum"),
    )
    per36 = 36.0 / g["minutes_tot"].clip(lower=1.0)
    g["reb36"] = g["reb_tot"] * per36
    g["ast36"] = g["ast_tot"] * per36
    g["pts36"] = g["pts_tot"] * per36
    g["archetype"] = np.select(
        [
            (g["ast36"] >= config.ARCHETYPE_AST36) & (g["reb36"] >= config.ARCHETYPE_REB36),
            g["ast36"] >= config.ARCHETYPE_AST36,
            g["reb36"] >= config.ARCHETYPE_REB36,
        ],
        ["hub", "playmaker", "big"],
        default="wing",
    )
    return g


# ---------------------------------------------------------------------------
# 2. Marginales joueur-saison avec shrinkage empirique de Bayes
# ---------------------------------------------------------------------------

def _beta_prior(k: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Prior Beta par moments. Si l'hétérogénéité observée n'excède pas le bruit
    binomial, on retombe sur un shrinkage fort plutôt que sur une variance
    négative."""
    n = np.asarray(n, dtype=float)
    k = np.asarray(k, dtype=float)
    m = k.sum() / max(n.sum(), 1.0)
    m = min(max(m, EPS), 1 - EPS)
    r = k / np.maximum(n, 1.0)
    w = n / n.sum()
    var_obs = float(np.sum(w * (r - m) ** 2))
    var_bin = m * (1 - m) * float(np.sum(w / np.maximum(n, 1.0)))
    excess = var_obs - var_bin
    conc = m * (1 - m) / excess - 1.0 if excess > 1e-9 else 200.0
    conc = float(np.clip(conc, 1.0, 1000.0))
    return m * conc, (1 - m) * conc


def _shrink_par_archetype(summary: pd.DataFrame) -> pd.DataFrame:
    """p_hat par joueur-saison et catégorie, prior estimé par archétype.

    Code de `DxD_algo` à l'identique : le profil NBA (`SHRINKAGE_USAGE_BANDS =
    None`) doit reproduire ses sorties tant que les bandes d'usage n'ont pas
    été mesurées sur NBA.
    """
    out = summary.copy()
    priors = []
    for cat in CATS:
        col = f"p_{cat}"
        out[col] = np.nan
        for arch, idx in out.groupby("archetype").groups.items():
            sub = out.loc[idx]
            a, b = _beta_prior(sub[f"k_{cat}"].values, sub["n_games"].values)
            out.loc[idx, col] = (sub[f"k_{cat}"] + a) / (sub["n_games"] + a + b)
            priors.append({"archetype": arch, "cat": cat, "alpha": a, "beta": b,
                           "prior_mean": a / (a + b), "conc": a + b})
    out.attrs["priors"] = pd.DataFrame(priors)
    return out


def shrink_marginals(summary: pd.DataFrame) -> pd.DataFrame:
    """p_hat par joueur-saison et catégorie, prior estimé par bande d'usage.

    Le prior est groupé par bande de `minutes_mean`, pas par archétype :
    l'archétype (profil per-36) est orthogonal au volume de minutes, et un
    seul prior par archétype tire les extrêmes d'usage vers une moyenne qui
    ne les concerne pas (mesuré : jusqu'à +3,5/-2,4 pt de biais monotone sur
    la marginale pts selon `minutes_mean`, cf. config.SHRINKAGE_USAGE_BANDS).
    `SHRINKAGE_USAGE_BANDS = None` : prior par archétype (profil NBA).
    """
    if config.SHRINKAGE_USAGE_BANDS is None:
        return _shrink_par_archetype(summary)
    out = summary.copy()
    n_bands = min(config.SHRINKAGE_USAGE_BANDS, out["minutes_mean"].nunique())
    out["usage_band"] = pd.qcut(out["minutes_mean"], n_bands, duplicates="drop")
    priors = []
    for cat in CATS:
        col = f"p_{cat}"
        out[col] = np.nan
        for band, idx in out.groupby("usage_band").groups.items():
            sub = out.loc[idx]
            a, b = _beta_prior(sub[f"k_{cat}"].values, sub["n_games"].values)
            out.loc[idx, col] = (sub[f"k_{cat}"] + a) / (sub["n_games"] + a + b)
            priors.append({"usage_band": str(band), "cat": cat, "alpha": a, "beta": b,
                           "prior_mean": a / (a + b), "conc": a + b})
    out.attrs["priors"] = pd.DataFrame(priors)
    return out


# ---------------------------------------------------------------------------
# 3. Probabilité « au moins 2 sur 3 » sous indépendance
# ---------------------------------------------------------------------------

def p_dd_independent(pa, pb, pc):
    """P(au moins 2 des 3) = papb + papc + pbpc - 2 papbpc."""
    pa, pb, pc = np.asarray(pa), np.asarray(pb), np.asarray(pc)
    return pa * pb + pa * pc + pb * pc - 2.0 * pa * pb * pc


# ---------------------------------------------------------------------------
# 4. Modèle M1 : marginales conditionnelles aux minutes
# ---------------------------------------------------------------------------

def _minutes_basis(dev: np.ndarray) -> np.ndarray:
    """Spline linéaire par morceaux sur l'écart de minutes au sein du
    joueur-saison. Nulle en dev=0, donc l'offset porte bien le niveau de base."""
    cols = [dev]
    for k in config.MINUTES_KNOTS:
        cols.append(np.maximum(dev - k, 0.0) - max(-k, 0.0))
    return np.column_stack(cols)


def fit_minutes_effect(df: pd.DataFrame, cat: str) -> dict:
    """GLM binomial, offset = logit(p_joueur_saison), design = base minutes.

    Seuls les coefficients de la base sont estimés : l'effet des minutes est
    poolé sur toute la ligue, le niveau reste propre à chaque joueur-saison.
    C'est ce qui garde l'identification purement intra-joueur.
    """
    import statsmodels.api as sm

    y = df[FLAG[cat]].values.astype(float)
    p0 = np.clip(df[f"p_{cat}"].values, EPS, 1 - EPS)
    offset = logit(p0)
    X = _minutes_basis(df["min_dev"].values)

    model = sm.GLM(y, X, family=sm.families.Binomial(), offset=offset)
    res = model.fit(maxiter=100)
    return {"cat": cat, "params": res.params, "res": res}


def recalibrate(df: pd.DataFrame, cat: str, params: np.ndarray) -> np.ndarray:
    """Décale l'intercept de chaque joueur-saison pour que la moyenne des
    probabilités prédites retombe sur le taux observé.

    Sans ce recentrage, l'ajout d'un effet minutes convexe déplace la moyenne et
    fabrique un biais de marginale qu'on lirait ensuite comme de la dépendance.
    """
    lin = _minutes_basis(df["min_dev"].values) @ params
    base = logit(np.clip(df[f"p_{cat}"].values, EPS, 1 - EPS))
    out = np.empty(len(df))

    for _, idx in df.groupby(["player_id", "season"]).indices.items():
        target = df[FLAG[cat]].values[idx].mean()
        eta = base[idx] + lin[idx]
        if target <= EPS:
            out[idx] = expit(eta - 8.0)
            continue
        if target >= 1 - EPS:
            out[idx] = expit(eta + 8.0)
            continue

        def gap(d, eta=eta, target=target):
            return expit(eta + d).mean() - target

        try:
            delta = brentq(gap, -10.0, 10.0, xtol=1e-8)
        except ValueError:
            delta = 0.0
        out[idx] = expit(eta + delta)
    return out


# ---------------------------------------------------------------------------
# 5. Diagnostics
# ---------------------------------------------------------------------------

def marginal_calibration(df: pd.DataFrame, pcols: dict, bins: int = 10,
                         by: str | None = None) -> pd.DataFrame:
    """Prédite vs observée par décile, globalement ou par groupe (`by`).

    Les déciles sont recalculés À L'INTÉRIEUR de chaque groupe quand `by` est
    fourni : sinon un groupe dont les probabilités sont concentrées dans une
    fourchette étroite se retrouve avec des bins vides ou trompeurs. C'est le
    diagnostic qui décide si un Δ de dépendance concentré sur un segment
    (ex : archétype 'big') est réel ou un artefact de marginale mal calibrée
    spécifiquement sur ce segment.
    """
    groups = {"ALL": np.ones(len(df), dtype=bool)}
    if by:
        groups = {str(v): (df[by] == v).values for v in df[by].dropna().unique()}

    rows = []
    for gname, mask in groups.items():
        sub = df.loc[mask]
        if len(sub) < bins * 20:  # échantillon trop mince pour des déciles fiables
            continue
        for cat, col in pcols.items():
            d = pd.DataFrame({"p": sub[col].values, "y": sub[FLAG[cat]].values})
            d["bucket"] = pd.qcut(d["p"], bins, duplicates="drop", labels=False)
            agg = d.groupby("bucket").agg(n=("y", "size"), p_pred=("p", "mean"),
                                          p_obs=("y", "mean")).reset_index()
            agg["cat"] = cat
            agg["group"] = gname
            agg["gap_pp"] = (agg["p_obs"] - agg["p_pred"]) * 100
            rows.append(agg)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["bucket", "n", "p_pred", "p_obs", "cat", "group", "gap_pp"])


def ece(df: pd.DataFrame, pcols: dict, bins: int = 10,
        by: str | None = None) -> pd.DataFrame:
    cal = marginal_calibration(df, pcols, bins, by=by)
    if cal.empty:
        return pd.DataFrame(columns=["group", "cat", "ece_pp"])
    return (cal.assign(w=lambda x: x["n"] / x.groupby(["group", "cat"])["n"].transform("sum"))
               .assign(contrib=lambda x: x["w"] * x["gap_pp"].abs())
               .groupby(["group", "cat"], as_index=False)["contrib"].sum()
               .rename(columns={"contrib": "ece_pp"}))


def residual_dependence(df: pd.DataFrame, pcols: dict,
                        by: str | None = None) -> pd.DataFrame:
    """Corrélation des résidus (y - p) par paire de catégories.

    C'est directement la quantité qu'une copule gaussienne devra reproduire.
    """
    resid = {c: df[FLAG[c]].values - df[pcols[c]].values for c in CATS}
    pairs = [("pts", "reb"), ("pts", "ast"), ("reb", "ast")]
    groups = {"ALL": np.ones(len(df), dtype=bool)}
    if by:
        for v in df[by].dropna().unique():
            groups[str(v)] = (df[by] == v).values

    rows = []
    for gname, mask in groups.items():
        if mask.sum() < 200:
            continue
        for a, b in pairs:
            ra, rb = resid[a][mask], resid[b][mask]
            if ra.std() < 1e-9 or rb.std() < 1e-9:
                continue
            rows.append({"group": gname, "pair": f"{a}-{b}", "n": int(mask.sum()),
                         "corr": float(np.corrcoef(ra, rb)[0, 1])})
    return pd.DataFrame(rows)


def bootstrap_cluster_delta(df: pd.DataFrame, mask: np.ndarray,
                            n_boot: int = 1000, seed: int = 13) -> np.ndarray:
    """Bootstrap par grappe (joueur-saison), pas par observation.

    Le SE reporté dans `dependence_gap` est une variance binomiale sur les
    lignes — une borne basse, puisqu'elle traite les ~30-70 matchs d'un même
    joueur-saison comme des tirages indépendants alors qu'ils partagent le
    même niveau intrinsèque et les mêmes tendances de rotation. Ce bootstrap
    rééchantillonne des JOUEUR-SAISONS entiers avec remise, ce qui restitue
    cette corrélation intra-grappe dans l'intervalle de confiance.

    Nécessite les colonnes `player_id`, `season`, `f_dd`, `p_ind_cond` — donc
    à appeler sur `res["games"]` (la sortie de `run()`), pas sur un
    sous-ensemble déjà tronqué de ces colonnes.

    Limite assumée : ne re-fitte pas le modèle de minutes à chaque tirage
    (trop coûteux pour un diagnostic exploratoire) — l'incertitude des
    paramètres du GLM minutes n'est donc pas propagée. Sous-estimation
    résiduelle, mais nettement moindre que le SE binomial naïf.
    """
    rng = np.random.default_rng(seed)
    sub = df.loc[mask].reset_index(drop=True)
    groups = sub.groupby(["player_id", "season"]).indices
    keys = list(groups.keys())
    n_keys = len(keys)
    if n_keys < 10:
        raise ValueError(f"Trop peu de joueur-saisons ({n_keys}) pour bootstrapper.")

    y = sub["f_dd"].values
    p_ind = sub["p_ind_cond"].values
    idx_by_key = [groups[k] for k in keys]

    deltas = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.integers(0, n_keys, size=n_keys)
        idx = np.concatenate([idx_by_key[i] for i in draw])
        deltas[b] = (y[idx].mean() - p_ind[idx].mean()) * 100.0
    return deltas


def dependence_gap(df: pd.DataFrame, pcols: dict, label: str,
                   by: str | None = None) -> pd.DataFrame:
    """Écart entre DD observé et DD sous indépendance, agrégé.

    delta_pp > 0 : le book qui multiplie ses marginales sous-évalue le DD.
    """
    p_ind = p_dd_independent(df[pcols["pts"]], df[pcols["reb"]], df[pcols["ast"]])
    d = pd.DataFrame({"y": df["f_dd"].values, "p_ind": np.asarray(p_ind)})
    d["group"] = df[by].values if by else "ALL"

    agg = d.groupby("group", as_index=False).agg(
        n=("y", "size"), p_obs=("y", "mean"), p_ind=("p_ind", "mean"))
    agg["delta_pp"] = (agg["p_obs"] - agg["p_ind"]) * 100
    # SE binomiale sur le taux observé : borne basse de l'incertitude, la
    # variance d'estimation de p_ind n'est pas propagée.
    agg["se_pp"] = np.sqrt(agg["p_obs"] * (1 - agg["p_obs"]) / agg["n"]) * 100
    agg["z"] = agg["delta_pp"] / agg["se_pp"].replace(0, np.nan)
    agg["model"] = label
    return agg


# ---------------------------------------------------------------------------
# 6. Pipeline
# ---------------------------------------------------------------------------

def run(df: pd.DataFrame) -> dict:
    summary = shrink_marginals(player_season_summary(df))

    keep = ["player_id", "season", "archetype", "minutes_mean"] + [f"p_{c}" for c in CATS]
    d = df.merge(summary[keep], on=["player_id", "season"], how="inner")
    d["min_dev"] = d["minutes"] - d["minutes_mean"]
    d["min_band"] = pd.cut(d["minutes"], [0, 12, 20, 28, 34, 100],
                           labels=["0-12", "12-20", "20-28", "28-34", "34+"])

    p_uncond = {c: f"p_{c}" for c in CATS}

    fits = {}
    for cat in CATS:
        fit = fit_minutes_effect(d, cat)
        d[f"pc_{cat}"] = recalibrate(d, cat, fit["params"])
        fits[cat] = fit
    p_cond = {c: f"pc_{c}" for c in CATS}

    # Population pertinente : définie sur le modèle conditionnel, la référence.
    d["p_ind_cond"] = p_dd_independent(d["pc_pts"], d["pc_reb"], d["pc_ast"])
    rel = d[(d["p_ind_cond"] >= config.RELEVANT_P_MIN)
            & (d["p_ind_cond"] <= config.RELEVANT_P_MAX)].copy()

    gaps = pd.concat([
        dependence_gap(d, p_uncond, "M0 (inconditionnel)"),
        dependence_gap(d, p_cond, "M1 (conditionnel minutes)"),
        dependence_gap(rel, p_uncond, "M0 | population pertinente"),
        dependence_gap(rel, p_cond, "M1 | population pertinente"),
    ], ignore_index=True)

    seg = pd.concat([
        dependence_gap(rel, p_cond, "M1 par archétype", by="archetype"),
        dependence_gap(rel, p_cond, "M1 par bande de minutes", by="min_band"),
    ], ignore_index=True)

    d0 = float(gaps.query("model == 'M0 | population pertinente'")["delta_pp"].iloc[0])
    d1 = float(gaps.query("model == 'M1 | population pertinente'")["delta_pp"].iloc[0])
    share = 1 - d1 / d0 if abs(d0) > 1e-9 else np.nan

    return {
        "summary": summary,
        "priors": summary.attrs["priors"],
        "games": d,
        "calibration": marginal_calibration(d, p_cond),
        "ece": ece(d, p_cond),
        "gaps": gaps,
        "segments": seg,
        "residual_corr": residual_dependence(rel, p_cond, by="archetype"),
        "minutes_fits": fits,
        "verdict": {
            "delta_uncond_pp": d0,
            "delta_cond_pp": d1,
            "share_explained_by_minutes": share,
            "kill_switch_threshold_pp": config.KILL_SWITCH_DELTA_PP,
            "passes": bool(d1 >= config.KILL_SWITCH_DELTA_PP),
        },
    }


def report(res: dict) -> str:
    v = res["verdict"]
    lines = [
        "=" * 74,
        "EXPÉRIENCE 0 — DÉPENDANCE PTS / REB / AST",
        "=" * 74,
        "",
        f"Observations joueur-match : {len(res['games']):,}",
        f"Joueur-saisons            : {len(res['summary']):,}",
        "",
        "--- 1. Calibration des marginales conditionnelles (à lire d'abord) ---",
        "Si l'ECE dépasse ~1 pt, le delta ci-dessous n'est pas de la dépendance",
        "mais de l'erreur de marginale. Réparer avant d'interpréter.",
        "",
        res["ece"].to_string(index=False),
        "",
        "--- 2. Écart DD observé vs indépendance ---",
        res["gaps"][["model", "group", "n", "p_obs", "p_ind", "delta_pp", "se_pp", "z"]]
            .to_string(index=False),
        "",
        "--- 3. Segmentation (M1, population pertinente) ---",
        res["segments"][["model", "group", "n", "p_obs", "p_ind", "delta_pp", "se_pp"]]
            .to_string(index=False),
        "",
        "--- 4. Corrélation résiduelle (cible de la copule) ---",
        res["residual_corr"].to_string(index=False),
        "",
        "=" * 74,
        f"Delta inconditionnel      : {v['delta_uncond_pp']:+.2f} pts",
        f"Delta conditionnel minutes: {v['delta_cond_pp']:+.2f} pts",
        f"Part expliquée par minutes: {v['share_explained_by_minutes']:.1%}",
        f"Seuil kill-switch         : {v['kill_switch_threshold_pp']:.2f} pts",
        "",
        "VERDICT : " + ("POURSUIVRE — dépendance résiduelle exploitable"
                        if v["passes"] else
                        "KILL — la jambe structurelle ne tient pas"),
        "=" * 74,
    ]
    return "\n".join(lines)
