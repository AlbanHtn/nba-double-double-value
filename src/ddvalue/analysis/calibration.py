"""Calibration : ECE, et surtout ce à quoi il faut la comparer.

POURQUOI CE MODULE EXISTE. L'Expected Calibration Error est un estimateur
**biaisé vers le haut**. Un modèle parfaitement calibré affiche une ECE
strictement positive, d'autant plus grande que les bandes sont peu peuplées :
chaque bande compare une fréquence observée bruitée à une probabilité prédite,
et on somme des valeurs absolues, donc le bruit ne se compense jamais.

La comparer à zéro est donc une erreur, et elle a été commise dans ce dépôt le
26 juillet 2026. Un ECE de 2,35 pt sur le segment GO (n = 2 057) avait été lue
comme « notre erreur dépasse l'edge recherché », alors qu'un modèle
PARFAITEMENT calibré y affiche 1,81 ± 0,56. La conclusion s'inversait une fois
la bonne référence calculée : p = 0,158, rien à signaler.

La référence correcte s'obtient par simulation sous l'hypothèse nulle : on
retire les issues selon les probabilités prédites elles-mêmes, on recalcule
l'ECE, et on regarde où tombe la valeur observée dans cette distribution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ddvalue import config


@dataclass
class CalibrationTest:
    ece: float             # ECE observée, en points de probabilité
    ece_null_mean: float   # ECE moyenne sous calibration parfaite
    ece_null_sd: float
    p_value: float         # P(ECE simulée >= ECE observée)
    n: int

    @property
    def suspect(self) -> bool:
        """Miscalibration détectable au seuil usuel de 5 %."""
        return self.p_value < 0.05


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error, en points de probabilité.

    À ne jamais interpréter seule : voir `calibration_test`.
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    b = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    total = 0.0
    for i in range(n_bins):
        s = b == i
        if s.sum():
            total += s.mean() * abs(p[s].mean() - y[s].mean())
    return 100.0 * total


def calibration_test(p: np.ndarray, y: np.ndarray, n_bins: int = 10,
                     n_sims: int = 400, seed: int = 0) -> CalibrationTest:
    """ECE observée, comparée à sa distribution sous calibration parfaite.

    L'hypothèse nulle n'est pas « ECE = 0 » mais « les issues sont tirées selon
    les probabilités prédites ». On simule donc y ~ Bernoulli(p) avec les MÊMES
    p, ce qui reproduit exactement la structure de bandes et les effectifs.

    Une p-value élevée ne prouve pas que le modèle est bon — elle dit qu'à
    cette taille d'échantillon, on ne peut pas le prendre en défaut. Sur un
    segment de 2 000 lignes, ça laisse passer des erreurs de l'ordre du point
    de probabilité. C'est une limite de la mesure, pas une garantie.
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    obs = ece(p, y, n_bins)
    rng = np.random.default_rng(seed)
    sims = np.array([ece(p, (rng.uniform(size=len(p)) < p).astype(float), n_bins)
                     for _ in range(n_sims)])
    return CalibrationTest(
        ece=obs, ece_null_mean=float(sims.mean()), ece_null_sd=float(sims.std()),
        p_value=float((sims >= obs).mean()), n=int(len(p)),
    )


def format_line(label: str, t: CalibrationTest, largeur: int = 26) -> str:
    """Ligne de rapport standardisée, pour que la référence soit toujours là."""
    marque = " <-- suspect" if t.suspect else ""
    return (f"  {label:<{largeur}}{t.n:7d}{t.ece:9.2f}"
            f"{t.ece_null_mean:8.2f} +-{t.ece_null_sd:4.2f}"
            f"{t.p_value:9.3f}{marque}")


def test_arret(p: np.ndarray, y: np.ndarray) -> dict:
    """Règle d'arrêt amendée le 03/10/2026 (`PRE_REGISTRATION_NBA.md` §9) :
    rejet si `calibration_test` donne p < ARRET_P_SEUIL, OU si
    `z = Σ(y − p) / √Σp(1 − p) ≤ −ARRET_Z_SEUIL` (surestimation détectable).
    `p` = P(DD | joue) des paris, `y` = 1 gagné / 0 perdu ; paris remboursés
    exclus en amont. Puissance faible : un non-rejet ne prouve aucun edge."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    t = calibration_test(p, y)
    var = float(np.sum(p * (1.0 - p)))
    z = float(np.sum(y - p) / np.sqrt(var)) if var > 0 else 0.0
    return {"n": int(len(p)), "ece_p_value": t.p_value, "z": z,
            "rejet": bool(t.p_value < config.ARRET_P_SEUIL
                          or z <= -config.ARRET_Z_SEUIL)}


def suivi_par_joueur(pred: pd.DataFrame, avant=None) -> pd.DataFrame:
    """Suivi cumulé par joueur sur `slate_prediction`, marqueurs ★ / ✗.

    Critère : `docs/DECISIONS.md`, 2026-10-01. Par joueur, sur toutes les
    évaluations résolues (toutes saisons et versions du modèle confondues) :
    `ecart = moyenne(dd − p)`, `z = Σ(dd − p) / √Σp(1 − p)` (variance exacte
    sous calibration parfaite), `ic95 = seuil × √Σp(1 − p) / n`. ★ si
    n ≥ SUIVI_MIN_EVALUATIONS et |z| < SUIVI_Z_SEUIL, ✗ au-delà, rien sous n.

    Évaluation résolue : `dd_reel` renseigné, c'est-à-dire joueur présent au
    box score. Un absent est EXCLU : un pari sur un non-partant est remboursé
    (amendement du 03/10/2026, qui annule le comptage à dd = 0 du 01/10). La
    probabilité suivie est donc P(DD | joue) : `p_dd_joue`, ou `p_dd / p_joue`
    sur les lignes antérieures à la colonne, ou `p_dd` à défaut des deux.

    `avant` : seules les soirées strictement antérieures comptent (liste
    pré-match du jour `avant`, sans fuite). Informatif uniquement : le
    résultat n'entre dans aucun calcul de P(DD), de cote ni de value.
    """
    d = pred.copy()
    d["slate_date"] = pd.to_datetime(d["slate_date"])
    if avant is not None:
        d = d[d["slate_date"] < pd.Timestamp(avant)]
    d = d[d["p_dd"].notna() & d["dd_reel"].notna()]
    d = d.assign(dd=d["dd_reel"].map(lambda v: float(bool(v))))

    p = d["p_dd"].astype(float)
    if "p_joue" in d.columns:
        p = (p / d["p_joue"].astype(float)).where(d["p_joue"].astype(float) > 0, p)
    if "p_dd_joue" in d.columns:
        p = d["p_dd_joue"].astype(float).where(d["p_dd_joue"].notna(), p)
    d = d.assign(resid=d["dd"] - p, var=p * (1.0 - p))
    g = d.sort_values("slate_date").groupby("player_id")
    out = pd.DataFrame({
        "n": g.size(),
        "resid": g["resid"].sum(),
        "var": g["var"].sum(),
    })
    if "player_name" in d.columns:
        out["player_name"] = g["player_name"].last()
    sd = np.sqrt(out["var"])
    out["ecart"] = out["resid"] / out["n"]
    out["ic95"] = config.SUIVI_Z_SEUIL * sd / out["n"]
    # variance nulle (p ∈ {0, 1} partout) : z = 0 sans résidu, infini sinon
    with np.errstate(divide="ignore", invalid="ignore"):
        out["z"] = np.where(out["resid"] == 0, 0.0, out["resid"] / sd)
    eligible = out["n"] >= config.SUIVI_MIN_EVALUATIONS
    out["marqueur"] = np.where(
        ~eligible, "",
        np.where(out["z"].abs() >= config.SUIVI_Z_SEUIL, "✗", "★"))
    return (out.drop(columns=["resid", "var"]).reset_index()
            .sort_values("player_id", ignore_index=True))
