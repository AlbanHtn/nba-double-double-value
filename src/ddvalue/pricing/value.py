"""Value = f(p_model, cote_marché). Le cœur du Bloc B, volontairement trivial.

p_model vient exclusivement du Bloc A (box scores). Ce module ne fait que la
comparaison finale — c'est la seule fonction du pipeline qui touche une cote.
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import config
from .devig import devig


@dataclass
class ValueBet:
    p_model: float
    odds: float
    p_market_devig: float
    overround: float
    edge_pp: float          # écart de probabilité, en points
    ev_per_unit: float      # espérance de gain pour 1 unité misée à `odds`
    is_value: bool


def evaluate(p_model: float, decimal_odds_yes: float, decimal_odds_no: float,
            min_edge_pp: float | None = None) -> ValueBet:
    """Évalue une jambe 'Oui' d'un marché binaire (ex : DD Oui/Non).

    min_edge_pp : seuil minimal pour déclarer value, `config.VALUE_THRESHOLD_PP`
    par défaut (2 pts). La valeur était auparavant une constante en dur ici,
    alors qu'elle sert aussi de référence au Bloc A (elle calibre le plancher
    d'ajustement du module minutes, cf. run_minutes_sensitivity.py) : elle vit
    donc dans config.py. Ordre de grandeur : un edge économiquement soutenable
    se situe entre 2 et 6 points, pas à 50 comme peut le suggérer un outil de
    scoring mal calibré.
    """
    if min_edge_pp is None:
        min_edge_pp = config.VALUE_THRESHOLD_PP
    d = devig([decimal_odds_yes, decimal_odds_no])
    return _build(p_model, decimal_odds_yes, d, min_edge_pp)


def _build(p_model: float, decimal_odds_yes: float, d, min_edge_pp: float
           ) -> "ValueBet":
    p_market = float(d.p_shin[0])

    edge_pp = (p_model - p_market) * 100.0
    ev_per_unit = p_model * (decimal_odds_yes - 1.0) - (1.0 - p_model)

    return ValueBet(
        p_model=p_model,
        odds=decimal_odds_yes,
        p_market_devig=p_market,
        overround=d.overround,
        edge_pp=edge_pp,
        ev_per_unit=ev_per_unit,
        is_value=bool(edge_pp >= min_edge_pp and ev_per_unit > 0),
    )


def min_odds_for_value(p_model: float, overround: float,
                       min_edge_pp: float | None = None) -> float | None:
    """Cote minimale à exiger pour que le pari soit value. Inverse d'`evaluate`.

    POURQUOI. Lire une cote chaque soir puis la faire redescendre dans le
    modèle est fastidieux et fragile. L'inverse est bien plus commode : le
    modèle publie AVANT la soirée un seuil par joueur, et il n'y a plus qu'à
    comparer avec ce qu'affiche l'opérateur. « Duren value au-dessus de 1,95 »
    se vérifie en une seconde sur un téléphone.

    LA DIFFICULTÉ, ET POURQUOI IL FAUT UN `overround`. Le dévigage a besoin des
    DEUX côtés du marché : sans la cote du Non, on ne peut pas retirer la marge
    du Oui. Il n'existe donc pas de seuil unique — il existe un seuil PAR
    hypothèse d'overround. C'est pour ça que cette fonction l'exige au lieu de
    le deviner : un seuil calculé en supposant 5 % de marge sur un marché qui
    en prend 10 % est un faux positif de value garanti.

    Tant que l'overround réel des opérateurs français sur le DD n'est pas
    relevé (cf. HANDOFF §5), la sortie utile n'est pas un nombre mais une
    petite grille — cf. `odds_threshold_grid`.

    DEUX CONDITIONS, ET CE N'EST PAS CELLE QU'ON CROIT QUI CONTRAINT.
    `evaluate` déclare value quand l'edge dépasse le seuil ET que l'espérance
    est positive. Ces deux critères ne coïncident PAS sur un marché avec marge,
    et la découverte est venue du test :

        p_model = 0,34, overround 8 %
        cote où l'edge atteint 2 pt  : 2,778  ->  EV = −0,049  (perdant !)
        cote où l'EV devient nulle   : 2,941

    L'edge se mesure contre le marché DÉVIGÉ — il dit si l'on est en désaccord
    avec le book. L'espérance se calcule à la cote RÉELLE, marge comprise — elle
    dit si le pari rapporte. Être en désaccord de 2 points avec un book qui
    prend 8 % de marge ne suffit pas à gagner de l'argent : la marge se paie
    quand même. Le seuil renvoyé est donc le maximum des deux, et c'est presque
    toujours l'espérance qui commande.

    Retourne `None` quand aucune cote ne satisfait les deux conditions à cet
    overround : ça arrive quand la marge mange à elle seule tout l'avantage,
    et c'est une information en soi.
    """
    from scipy.optimize import brentq

    if min_edge_pp is None:
        min_edge_pp = config.VALUE_THRESHOLD_PP
    if overround <= 1.0:
        raise ValueError("overround doit être > 1 (1.06 pour 6 % de marge).")

    # Le couple (Oui, Non) doit rester composé de deux cotes > 1 :
    #   1/O_oui + 1/O_non = overround, et chacune des deux < 1.
    # D'où 1/O_oui strictement entre (overround - 1) et 1.
    pi_min, pi_max = overround - 1.0, 1.0

    def edge(pi_oui: float) -> float:
        o_oui = 1.0 / pi_oui
        o_non = 1.0 / (overround - pi_oui)
        p_marche = float(devig([o_oui, o_non]).p_shin[0])
        return (p_model - p_marche) * 100.0 - min_edge_pp

    lo, hi = pi_min + 1e-9, pi_max - 1e-9
    # L'edge décroît quand pi_oui monte (cote plus courte = marché plus cher).
    if edge(lo) < 0.0:
        return None          # même la cote la plus longue ne suffit pas
    if edge(hi) > 0.0:
        seuil_edge = float(1.0 / hi)      # edge atteint même à la cote la plus courte
    else:
        seuil_edge = float(1.0 / brentq(edge, lo, hi, xtol=1e-12))

    # Seconde condition : espérance positive à la cote RÉELLE (marge comprise).
    # EV = p_model * (o - 1) - (1 - p_model) > 0  <=>  o > 1 / p_model.
    if p_model <= 0.0:
        return None
    seuil_ev = 1.0 / p_model

    seuil = max(seuil_edge, seuil_ev)
    # La cote doit rester compatible avec l'overround supposé : au-delà, le
    # couple Oui/Non ne peut plus exister.
    if 1.0 / seuil <= pi_min:
        return None
    return float(seuil)


def cote_mini_prix_unique(p_model: float,
                          min_edge_pp: float | None = None) -> float | None:
    """Cote Oui minimale sur un marché à UN SEUL prix (Winamax, DD).

    Règle de déclenchement amendée le 01/10/2026 (PRE_REGISTRATION_NBA §9,
    DECISIONS.md, appliquée aux deux ligues) : `p_model − 1/cote ≥ seuil`,
    l'écart étant mesuré contre la probabilité implicite BRUTE de la cote,
    marge incluse. Aucun dévigage, aucune hypothèse d'overround — sans cote
    Non, `min_odds_for_value` se réduit à `1/p_model` (espérance nulle) et
    n'applique jamais le seuil d'edge.

    Implique une espérance strictement positive : `p − 1/cote ≥ s > 0`
    donne `p × cote > 1`. Retourne `None` si `p_model ≤ seuil` : aucune cote
    ne peut alors suffire.
    """
    if min_edge_pp is None:
        min_edge_pp = config.VALUE_THRESHOLD_PP
    marge = p_model - min_edge_pp / 100.0
    if marge <= 0.0:
        return None
    return float(1.0 / marge)


def odds_threshold_grid(p_model: float,
                        overrounds: list[float] | None = None,
                        min_edge_pp: float | None = None) -> list[dict]:
    """Seuil de cote pour plusieurs hypothèses d'overround.

    C'est la sortie exploitable au quotidien tant que la marge réelle des
    opérateurs n'est pas relevée : on lit la ligne correspondant à l'overround
    constaté sur le couple Oui/Non affiché, et on compare.

    Chaque ligne indique aussi QUELLE condition mord, et le résultat est
    contre-intuitif : c'est à FAIBLE marge que l'edge contraint, pas à forte.
    Sur un marché sans marge, exiger 2 points d'écart avec le book impose une
    cote de 3,125 pour un modèle à 34 %, quand le simple point mort est à
    2,941. Plus la marge monte, plus le dévigage creuse l'écart entre la cote
    affichée et la probabilité vraie, donc plus l'edge de 2 points est atteint
    tôt — et c'est l'espérance qui reprend la main, jusqu'à ce que la marge
    dévore tout l'avantage.

    Conséquence opérationnelle : le seuil est sensible à l'hypothèse
    d'overround dans la zone des marges faibles, et insensible au-delà. Sur des
    props joueur français, où la marge est plutôt élevée, une erreur
    d'hypothèse sera donc probablement sans conséquence — mais ça reste à
    vérifier plutôt qu'à supposer.
    """
    overrounds = overrounds or list(config.OVERROUND_GRID)
    seuil_ev = 1.0 / p_model if p_model > 0 else float("inf")
    out = []
    for r in overrounds:
        seuil = min_odds_for_value(p_model, r, min_edge_pp)
        if seuil is None:
            contrainte = "aucune value possible"
        elif abs(seuil - seuil_ev) < 1e-9:
            contrainte = "espérance"
        else:
            contrainte = "edge"
        out.append({"overround": r, "marge_pct": 100.0 * (r - 1.0),
                    "cote_mini": seuil, "contrainte": contrainte})
    return out


def kelly_fraction(p_model: float, decimal_odds: float) -> float:
    """Fraction de Kelly plein — à titre diagnostique uniquement.

    Le protocole retenu est 1u flat tant que le CLV n'est pas validé sur
    ~300 paris (cf. README) : Kelly suppose l'edge connu avec certitude, ce
    qui n'est précisément pas notre situation tant qu'on n'a pas d'historique
    de cotes réelles. On le calcule pour comparaison, jamais pour sizer.
    """
    b = decimal_odds - 1.0
    q = 1.0 - p_model
    f = (b * p_model - q) / b
    return max(f, 0.0)
