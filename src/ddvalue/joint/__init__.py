"""Module `joint` : marginales + dépendance -> P(double-double).

C'est le module qui porte la thèse d'edge. Tout le pari du projet tient en une
phrase : si le bookmaker price le DD en multipliant ses marginales dévigées —
donc en supposant l'indépendance de pts, reb et ast — il se trompe
systématiquement, parce que les trois compteurs partagent les minutes jouées.

Ce module calcule les deux quantités et leur écart :

    P(DD) sous copule gaussienne     <- ce qu'on pense être vrai
    P(DD) sous indépendance          <- ce que le book est soupçonné de faire
    ----------------------------------
    l'écart EST l'edge présumé

Le mot « présumé » compte. Tant qu'aucune cote DD réelle n'est observée, cet
écart est une hypothèse sur la méthode du book, pas une mesure de son erreur.
C'est précisément ce que le test diagnostic d'octobre doit trancher (HANDOFF
§5) : reconstruire les marginales implicites du marché, vérifier qu'elles
collent aux nôtres, PUIS comparer les joints. Un désaccord de joint à
marginales égales est un signal d'edge ; un désaccord de marginale est
probablement notre erreur.

Corrélations mesurées sur les scores normaux (PIT randomisée) :

    archétype       pts-reb   pts-ast   reb-ast
    big             +0,1110   +0,0012   +0,0557
    playmaker       +0,0404   -0,0292   +0,0677
    wing            +0,0472   +0,0045   +0,0660

Les valeurs `big` recoupent celles de l'Expérience 0 (+0,096 et +0,052),
obtenues par un chemin de calcul entièrement différent. C'est une validation
croisée de la chaîne, pas une redite.
"""

from .copula import (
    correlation_by_archetype,
    dd_probability_copula,
    dd_probability_independent,
    normal_scores,
)

__all__ = ["correlation_by_archetype", "dd_probability_copula",
           "dd_probability_independent", "normal_scores"]
