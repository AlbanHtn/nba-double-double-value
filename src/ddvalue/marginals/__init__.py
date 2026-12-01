"""Module `marginals` : compteurs attendus -> distribution de chaque catégorie.

Binomiale négative par catégorie, avec deux raffinements que la mesure a
imposés et un troisième qu'elle a rendu inutile.

**La surdispersion est PROPORTIONNELLE à la moyenne, pas constante.** Mesuré
sur 2025-26, le rapport variance/moyenne des points vaut 2,32 / 2,53 / 2,54 /
2,23 selon la bande de niveau — quasi constant — alors que le `k` d'une NB
ajustée bande par bande passe de 1,97 à 16,83. Autrement dit la bonne
paramétrisation est quasi-poissonienne :

    Var = phi × mu     donc     k = mu / (phi - 1)

Un `k` fixe, qui est le réflexe, sous-estime la dispersion des petits scoreurs
et la surestime chez les gros.

**Il reste un biais multiplicatif de moyenne.** Les compteurs prédits sont
systématiquement bas de 1,9 % sur les points et 2,2 % sur les passes. Cause
probable : un joueur en rythme joue PLUS de minutes ET produit à un meilleur
taux dans ces matchs-là ; un taux moyenné sur toute la saison, appliqué aux
possessions d'un soir, manque cette corrélation. Un facteur de recalibration
estimé sur les saisons antérieures corrige le premier ordre.

**Le modèle compositionnel FGA→FG→3P→FT n'a PAS été nécessaire.** HANDOFF le
prévoyait en plan B si les points décrochaient au seuil, et ils décrochaient
bien (ECE 3,69 pt). Mais les deux corrections ci-dessus suffisent :

    NB k fixe (état initial)      ECE 3,69 pt
    NB k proportionnel            ECE 2,22 pt
    NB k proportionnel + biais    ECE 1,69 pt   <- sous le seuil de value

La justification théorique du compositionnel reste valide — les points ne sont
pas un comptage d'événements unitaires mais 2×FG2 + 3×FG3 + FT, ce qui explique
mécaniquement la surdispersion (variance observée 74,6 contre 10,8 pour une
Poisson). Simplement, la forme quasi-poissonienne capture cet effet sans avoir
à modéliser quatre distributions supplémentaires.
"""

from .counts import (
    estimate_dispersion,
    nb_params,
    prob_at_least,
    quantile_transform,
)

__all__ = ["estimate_dispersion", "nb_params", "prob_at_least",
           "quantile_transform"]
