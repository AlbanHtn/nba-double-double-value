"""Binomiale négative quasi-poissonienne, par catégorie."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .. import config


@dataclass
class Dispersion:
    """Paramètres de forme d'une catégorie, estimés sur le passé.

    `phi`     — rapport variance/moyenne. À 1, la Poisson suffit.
    `biais`   — facteur multiplicatif de recalibration de la moyenne.
    `n`       — taille de l'échantillon d'estimation, pour information.
    """
    phi: float
    biais: float
    n: int


def estimate_dispersion(observed: np.ndarray, predicted: np.ndarray
                        ) -> Dispersion:
    """Estime `phi` et le facteur de biais sur un échantillon PASSÉ.

    Les deux quantités doivent impérativement venir de saisons antérieures à
    celle qu'on prédit. Les estimer sur la saison de test reviendrait à se
    recalibrer sur la réponse — la forme la plus élégante de fuite temporelle,
    et la plus facile à ne pas voir.

        phi   = moyenne des résidus au carré / moyenne prédite
        biais = moyenne observée / moyenne prédite
    """
    y = np.asarray(observed, dtype=float)
    mu = np.asarray(predicted, dtype=float)
    if len(y) == 0:
        return Dispersion(phi=1.0, biais=1.0, n=0)
    mu_bar = max(float(mu.mean()), 1e-9)
    phi = float(np.mean((y - mu) ** 2) / mu_bar)
    return Dispersion(phi=max(phi, config.MARGINALS_PHI_MIN),
                      biais=float(y.mean() / mu_bar), n=int(len(y)))


def nb_params(mu: np.ndarray, phi: float) -> tuple[np.ndarray, np.ndarray]:
    """Paramètres (k, p) d'une NB de moyenne `mu` et variance `phi × mu`.

    Var(NB) = mu + mu²/k. En imposant Var = phi·mu il vient k = mu/(phi−1),
    donc un k qui CROÎT avec la moyenne — c'est tout l'objet du module.

    Quand phi tend vers 1, k diverge et la NB tend vers la Poisson, ce qui est
    le comportement voulu : les rebonds (phi = 1,12) et les passes (phi = 1,15)
    sont presque poissoniens, les points (phi = 2,43) ne le sont pas du tout.
    """
    mu = np.maximum(np.asarray(mu, dtype=float), config.MARGINALS_MU_MIN)
    phi = max(float(phi), config.MARGINALS_PHI_MIN)
    k = mu / (phi - 1.0)
    return k, k / (k + mu)


def prob_at_least(mu: np.ndarray, phi: float,
                  seuil: int | None = None) -> np.ndarray:
    """P(compteur >= seuil). C'est la sortie que consomme le module `joint`."""
    seuil = config.DD_THRESHOLD if seuil is None else seuil
    k, p = nb_params(mu, phi)
    return stats.nbinom.sf(seuil - 1, k, p)


def quantile_transform(u: np.ndarray, mu: np.ndarray, phi: float) -> np.ndarray:
    """Transforme des uniformes en compteurs suivant la NB voulue.

    C'est la porte d'entrée de la copule : le module `joint` tirera des
    uniformes CORRÉLÉES (via une gaussienne multivariée) et les fera passer
    ici pour obtenir des triplets (pts, reb, ast) qui respectent à la fois les
    marginales de ce module et la structure de dépendance mesurée en Exp0.

    Écrit ici plutôt que dans `joint` parce que c'est la marginale qui sait
    s'inverser, pas la copule.
    """
    k, p = nb_params(mu, phi)
    return stats.nbinom.ppf(np.clip(np.asarray(u, dtype=float), 1e-12,
                                    1 - 1e-12), k, p)


def fit_all(passe: pd.DataFrame, pred_prefix: str = "pred_"
            ) -> dict[str, Dispersion]:
    """Estime la dispersion des trois catégories sur un échantillon passé."""
    return {c: estimate_dispersion(passe[c].to_numpy(),
                                   passe[f"{pred_prefix}{c}"].to_numpy())
            for c in config.CATEGORIES}


def fit_by_archetype(passe: pd.DataFrame, pred_prefix: str = "pred_"
                     ) -> dict[str, dict[str, Dispersion]]:
    """Dispersion et biais estimés PAR ARCHÉTYPE, avec repli sur le global.

    POURQUOI C'EST NÉCESSAIRE. Calibré sur la population entière, le modèle
    affiche 1,69 / 0,23 / 0,17 pt d'ECE — excellent. Restreint au segment qui
    porte tout le projet (`big`, zone de bascule), il s'effondre : **2,03 pt
    sur les points et 2,38 pt sur les rebonds**, soit dix fois pire pour les
    rebonds. Les deux catégories y SOUS-estiment.

    Ce n'est pas une surprise, c'est le diagnostic de l'Expérience 0 qui
    revient : ECE des rebonds à 1,54 chez `big` contre 0,24-0,30 ailleurs. Il y
    était noté « point ouvert non bloquant, à traiter dans le module rates de
    production ». Il est devenu bloquant, parce que l'erreur de calibration
    (2,4 pt) y dépasse l'edge recherché (1 pt).

    Un archétype trop peu peuplé retombe sur les paramètres globaux — une
    dispersion légèrement inadaptée vaut mieux qu'une dispersion estimée sur
    du bruit.
    """
    globaux = fit_all(passe, pred_prefix)
    out = {"_global": globaux}
    if "archetype" not in passe.columns:
        return out
    for arch, g in passe.groupby("archetype"):
        if len(g) < config.MARGINALS_MIN_ROWS_ARCHETYPE:
            continue
        out[str(arch)] = fit_all(g, pred_prefix)
    return out
