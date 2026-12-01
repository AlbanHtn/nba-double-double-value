"""Module `possessions` : minutes -> possessions offensives du joueur.

Volontairement MINCE, et c'est une décision de mesure, pas de paresse. Trois
chiffres l'ont dictée (cf. `scripts/run_possessions_report.py`) :

- le pace ne pèse que **0,98 %** de la variance des possessions d'un joueur,
  le reste venant des minutes (coefficient de variation 4,7 % contre 47,4 %) ;
- il est à peine prévisible : RMSE 4,54 pour le meilleur modèle contre 4,97
  pour la simple moyenne de ligue, soit 9 % de gain sur un écart-type de 4,96 ;
- surtout, modéliser les taux **par possession plutôt que per-36** — ce qui est
  la justification affichée du module — ne gagne que **0,45 % / 0,38 % / 0,09 %**
  de RMSE sur pts / reb / ast, les deux prédictions corrélant à 0,996.

Le module existe donc parce que la quantité par possession est la bonne
quantité théorique et qu'elle est gratuite à calculer, pas parce qu'elle change
le résultat. Aucune machinerie distributionnelle propre : la distribution des
possessions se déduit de celle des minutes par un facteur d'échelle.
"""

from .pace import (
    game_pace,
    player_possessions,
    team_possessions,
    walk_forward_pace,
)

__all__ = ["game_pace", "player_possessions", "team_possessions",
           "walk_forward_pace"]
