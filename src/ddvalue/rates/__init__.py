"""Module `rates` : possessions -> compteurs attendus pts / reb / ast.

Taux par possession, estimés en glissant (aucune information du futur) avec un
shrinkage bayésien conjugué Gamma-Poisson vers un prior de saison précédente,
lui-même adossé à la moyenne d'archétype pour les joueurs sans passé.

Deux mesures ont guidé la conception (`scripts/run_rates_report.py`) :

- **Les taux par possession sont très stables d'une saison à l'autre** —
  corrélation N/N+1 de **+0,947** pour les rebonds, +0,889 pour les passes,
  +0,836 pour les points. C'est le rebond, pilier du DD chez les intérieurs,
  qui se transporte le mieux. Le shrinkage doit donc être léger, et il l'est :
  le K est estimé par méthode des moments, pas choisi.

- **L'ajustement rebonds adverse est réel mais modeste.** Les équipes diffèrent
  de 15 % d'amplitude sur les rebonds concédés par possession, et cet écart est
  stable d'une moitié de saison à l'autre (corrélation +0,585). Son effet sur
  la probabilité au seuil de 10 vaut 2,80 pt en moyenne et jusqu'à 11,57 pt.
"""

from .player_rates import (
    opponent_rebound_factor,
    predict_counts,
    walk_forward_rates,
)

__all__ = ["opponent_rebound_factor", "predict_counts", "walk_forward_rates"]
