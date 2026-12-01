"""Conversion de cotes et dévigage.

Ce module n'a AUCUNE dépendance à un historique : il consomme une cote au
moment où elle existe. Il est donc testable et utilisable dès aujourd'hui,
même sans une seule cote DD réelle en base — c'est tout l'intérêt de séparer
le moteur de probabilité (Bloc A, entraîné sur box scores) du comparateur de
marché (Bloc B, ci-dessous).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

EPS = 1e-9


# ---------------------------------------------------------------------------
# Conversion de format
# ---------------------------------------------------------------------------

def american_to_decimal(american: float) -> float:
    """+450 -> 5.5 ; -900 -> 1.1111..."""
    if american > 0:
        return 1.0 + american / 100.0
    return 1.0 + 100.0 / abs(american)


def decimal_to_american(decimal: float) -> float:
    if decimal >= 2.0:
        return (decimal - 1.0) * 100.0
    return -100.0 / (decimal - 1.0)


def implied_prob(decimal_odds: float) -> float:
    """Probabilité implicite brute (avec marge), sans dévigage."""
    return 1.0 / decimal_odds


# ---------------------------------------------------------------------------
# Dévigage — méthode Shin
# ---------------------------------------------------------------------------
#
# La dévigation proportionnelle (p_i = pi_i / sum(pi_i)) sur-attribue de la
# probabilité au longshot dans un marché asymétrique : elle traite tout
# l'overround comme une marge multiplicative uniforme, alors qu'une partie de
# l'overround d'un book vient de la protection contre les parieurs informés,
# et cette protection pèse davantage sur le favori. Shin (1992/1993) modélise
# une fraction z d'"insiders" et résout :
#
#   p_i = [ sqrt(z^2 + 4(1-z) * pi_i^2 / S) - z ] / (2 * (1-z))
#
# avec pi_i = 1/cote_i, S = somme(pi_i), sous contrainte somme(p_i) = 1.
# Se généralise à n issues ; le cas binaire (Oui/Non du marché DD) en est un
# cas particulier, résolu par la même formule.


def _shin_p_given_z(pi: np.ndarray, z: float) -> np.ndarray:
    """Aucun cas particulier nécessaire : le seul pôle est z->1 (dénominateur
    1-z), déjà évité par la borne z_hi dans shin_devig. À z=0 la formule est
    parfaitement définie et vaut pi/sqrt(S) — PAS pi/S (proportionnel).
    Un ancien cas particulier renvoyait pi/S ici ; comme pi/S somme
    trivialement à 1, gap(0) valait alors exactement 0 et brentq s'arrêtait
    immédiatement en z=0, ce qui faisait silencieusement dégénérer Shin en
    proportionnel sur tous les marchés. Détecté par test_shin_symmetric vs
    un cas asymétrique — cf. scripts/test_pricing.py.
    """
    S = pi.sum()
    inside = z * z + 4.0 * (1.0 - z) * (pi * pi) / S
    return (np.sqrt(inside) - z) / (2.0 * (1.0 - z))


def shin_devig(decimal_odds: list[float]) -> np.ndarray:
    """Dévigage de Shin, n issues. Retourne les probabilités vraies, somme=1."""
    pi = np.array([1.0 / o for o in decimal_odds], dtype=float)
    S = pi.sum()

    if S <= 1.0 + 1e-6:
        # marché sans marge (ou négatif — erreur de saisie) : rien à corriger
        return pi / S

    def gap(z: float) -> float:
        return _shin_p_given_z(pi, z).sum() - 1.0

    # z=0 sous-vise toujours (gap>0 car S>1) ; z proche de 1 sur-corrige.
    z_hi = 1.0 - 1e-9
    z = brentq(gap, 0.0, z_hi, xtol=1e-12)
    return _shin_p_given_z(pi, z)


def proportional_devig(decimal_odds: list[float]) -> np.ndarray:
    """Dévigage proportionnel — pour comparaison, pas pour la production."""
    pi = np.array([1.0 / o for o in decimal_odds], dtype=float)
    return pi / pi.sum()


@dataclass
class DevigResult:
    decimal_odds: list[float]
    overround: float
    p_shin: np.ndarray
    p_proportional: np.ndarray


def devig(decimal_odds: list[float]) -> DevigResult:
    pi = np.array([1.0 / o for o in decimal_odds])
    return DevigResult(
        decimal_odds=decimal_odds,
        overround=float(pi.sum()),
        p_shin=shin_devig(decimal_odds),
        p_proportional=proportional_devig(decimal_odds),
    )
