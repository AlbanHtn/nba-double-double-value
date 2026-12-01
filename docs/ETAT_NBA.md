# ÉTAT — NBA

> Source de vérité de l'état courant. **Plafond : 150 lignes.** Ce qui est
> résolu part dans le journal historique (document privé), ce qui est arbitré
> part dans `DECISIONS.md`.
> Si ce fichier dépasse 150 lignes, c'est qu'il contient de l'historique.
>
> Distillé le 29/09/2026 d'un état antérieur (document privé, dernière mise à
> jour 28/07/2026). Les passages non repris ici sont dans le journal historique
> (document privé), tels quels.
>
> Dernière mise à jour : 29/11/2026

---

## 1. Où on en est

Chaîne causale écrite et testée dans le dépôt d'origine, privé (28/07/2026). La réallocation
après absence déclarée (`minutes/reallocation.py`, support de la thèse
informationnelle), signalée non branchée par l'audit 2026-10 (C10 et point 5),
est branchée depuis le 04/10/2026 dans le chemin pré-match NBA
(`pipeline.predict_pregame_slate`, `PREGAME_REALLOCATION = True`), pas dans
`predict_slate` (rétrospectif) ; neutralisée en WNBA (DECISIONS, 29/11/2026) :
disponibilité → minutes → possessions → taux → compteurs → joint → P(DD) →
value. Seul module vide : `storage` (scraper de cotes, capture de clôture),
impossible à écrire sans les pages réelles des opérateurs. Base NBA en
`data/nba/` : saisons 2023-24 à 2025-26, rapports d'absence 2025-26 complets
(164 dates). Pré-enregistrement gelé (`docs/PRE_REGISTRATION_NBA.md`).
**Construction terminée, validation impossible avant les premières cotes.**

**Impact de la fusion (23/09/2026)** : six briques arrivent du dépôt WNBA et
n'ont jamais tourné sur données NBA — `recency.py`, `run_slate_pregame.py`,
`prep_slate_template.py`, `run_slate_bilan.py`, `run_morning_routine.py`, les
balayages `sweep_form_*.py`. Aucune n'est réputée valide côté NBA tant qu'elle
n'a pas produit un résultat vérifié sur données NBA réelles.

## 2. Thèse d'edge

La thèse **informationnelle** (le book réajuste lentement les marchés
secondaires après une absence déclarée) a pris le pas sur la thèse
**structurelle** (dépendance pts/reb/ast ignorée), dans un rapport d'environ
9 pour 1, en points de P(DD) — **chiffrage non confirmé** : le rapport
versionné (`reports/nba/reallocation_report.txt`) donne −1,42 min (5,6 pt),
α = 0,156, β = 2,0, avec une autre définition du cas visé que les +2,20 min
ci-dessous (audit C10) ; et la pente de 3,94 pt/min est poolée entre joueurs,
pas intra-joueur (C11). À trancher par la mesure M5 :

| Thèse | Effet mesuré | En pt de P(DD) |
|---|---|---|
| Structurelle | écart copule − indépendance, +0,96 moyen | 0,96 |
| Informationnelle | biais de baseline quand un titulaire du même poste manque, +2,20 min | 8,7 |

La thèse structurelle seule produit **zéro pari** (0 joueur sur 66 au-dessus
du seuil de 2 pt, soirée du 12/04). Elle reste dans le Monte-Carlo comme
correctif de second ordre, elle ne déclenche rien seule.

Le rapport d'absence est republié 8 à 10 fois par jour et parsé
automatiquement : plus besoin de veille nocturne. 21 joueurs ont changé de
statut entre la version de 13h et celle de 17h le 12/04, presque tous
QUESTIONABLE → OUT.

**Question ouverte non résolue** : à quelle heure faut-il parier. Elle exige
l'historique horodaté des rapports, que seule la collecte en temps réel produit.

## 3. Ce que la mesure a falsifié

Les trois prescriptions abandonnées sont dans `DECISIONS.md` (2026-07-28).
Falsification encore vivante, qui empêche de reconstruire quelque chose :

- **Le rapport officiel brut est pire que la déduction depuis le box score** :
  vacance médiane 202,9 min contre 93,6, parce qu'il liste les blessés de
  longue durée qui ne libèrent rien. Toujours appliquer le filtre de rotation
  de `reallocation.py`.
- **« Un coéquipier est sur le rapport » ne discrimine rien** : vrai 96 % des
  soirs (G-League, repos mineurs). Isoler le mécanisme demande le filtre de
  rotation, pas fait.

## 4. Ce qui reste à faire

Ordre de priorité, révisé le 23/09/2026 :

| # | Action | Bloquant pour | Statut |
|---|---|---|---|
| 1 | Migration en dépôt unique | tout le reste | faite, 01/10/2026 (document privé) |
| 2 | Amendements au pré-enregistrement | la 1re cote vue | fait, 01/10/2026 (`130e19c`) ; journal, `log_bet.py` et liste pré-match alignés |
| 3 | Collecte des rapports d'absence NBA, dès la présaison | la thèse informationnelle | tâche `DDValue-Absence` réactivée le 01/10/2026 (horaire, 14h-4h) ; premier match de présaison le 03/10 — vérifier ce jour-là log et lignes en base |
| 4 | Valider les six briques portées sur données NBA | la liste pré-match | chemin pré-match validé par M1 (04/10) ; gabarit, bilan et routine du matin à valider sur les premières soirées réelles |
| 5 | Vue de suivi cumulé par joueur + marqueur ★ | le suivi de saison | fait, 01/10/2026 (cloud, fusionné dans `main`) ; validé en local sur le bilan WNBA d'août : 50 joueuses, n ≤ 5, aucun marqueur, comme attendu ; premiers ★ / ✗ NBA vers mi-saison |
| 6 | Ce que le KILL Exp0 WNBA implique pour la thèse NBA | rien | fait : aucune conséquence (DECISIONS, 01/10/2026) |
| 7b | Ajouter 2026-27 à `SEASONS` NBA, puis réactiver `DDValue-Matin` et `DDValue-Gabarit` | la liste pré-match | avant le début de saison régulière ; désactivées d'ici là (présaison exclue). **Bloquant depuis M2 (03/10)** : la liste refuse toute soirée dont la saison manque à `SEASONS` |
| 6b | Sauvegarde quotidienne de `data/` (`DDValue-Sauvegarde`, 12h) | la survie des rapports d'absence collectés | en service depuis le 03/10/2026 (sauvegarde locale, hors dépôt public), restauration vérifiée ligne à ligne ; preuve quotidienne = ligne OK dans `logs/backup.log` |
| 6c | Audit de méthode (`docs/AUDIT_2026-10.md`) | la 1re cote vue | M2, M3 faits et validés sur données réelles (03/10) ; **M1 fait le 04/10** : FORM_* WNBA rejetés, mémoire longue en production (DECISIONS). **M5 fait le 04/10** : réallocation après absence déclarée branchée dans le chemin pré-match (manque sur les signalés +1,23 -> +0,86 pt) ; version symétrique à mesurer sur 2026-27. Restent M4 (après 3-4 semaines de collecte), M6, M7 |
| 7 | `storage` : scraper de cotes et capture de clôture | la validation d'edge | bloqué jusqu'aux premières cotes |
| 8 | Ré-estimer `α` de la réallocation sur absences déclarées | la thèse informationnelle | quelques semaines de rapports |

**Rappel du protocole de saison (document privé)** : la collecte des rapports d'absence est
l'action la plus rentable disponible et elle est irréversible dans le temps —
ce qui n'est pas collecté le jour J est perdu définitivement.

## 5. Chiffres à ne pas re-dériver

`[?]` : non consigné dans l'état antérieur (document privé), ne pas inventer.

| Quantité | Valeur | Mesuré le | n |
|---|---|---|---|
| Valeur d'une minute de jeu (`big`, 20-34 min) | 3,94 pt de P(DD) | ≤ 28/07/2026 | `[?]` |
| Écart copule − indépendance (moyen / médian / max) | +0,96 / +1,07 / +2,13 pt | ≤ 28/07/2026 | `[?]` |
| Joueurs au-dessus du seuil, thèse structurelle seule | 0 / 66 | 12/04/2026 | 66 |
| Biais de baseline, titulaire du même poste absent | +2,20 min (8,7 pt) | ≤ 28/07/2026 | `[?]` |
| Effet de remplacement moyen | +1,40 min (5,5 pt) | ≤ 28/07/2026 | `[?]` |
| RMSE minutes / σ médian | 7,17 / 7,01 min | ≤ 28/07/2026 | `[?]` |
| Couverture intervalles minutes (50 / 80 / 95 nominal) | 51,2 / 82,0 / 95,2 % | ≤ 28/07/2026 | `[?]` |
| Surdispersion φ pts / reb / ast | 2,432 / 1,117 / 1,153 | ≤ 28/07/2026 | `[?]` |
| Poids du prior des taux K pts / reb / ast | 51 / 63 / 78 poss. | ≤ 28/07/2026 | `[?]` |
| Réallocation α, β | 0,095, 1,0 | ≤ 28/07/2026 | `[?]` |
| Corrélations résiduelles `big` pts-reb / pts-ast / reb-ast | +0,1094 / +0,0018 / +0,0499 | ≤ 28/07/2026 | `[?]` |
| ECE au seuil pts / reb / ast | 1,69 / 0,23 / 0,17 pt | ≤ 28/07/2026 | `[?]` |
| P(joue) mesuré OUT / DOUBTFUL / QUESTIONABLE / PROBABLE / AVAILABLE | 0,08 / 2,26 / 49,26 / 90,94 / 85,83 % | 02/08/2026 | 89 582 |
| Déclarés vs déduits (après filtre de rotation) : vacance médiane | 92,0 / 93,6 min | 12/04/2026 | 104 / 129 absents |

## 6. Réserves acceptées, non résolues

Ce que l'on sait faux ou fragile et que l'on a choisi de ne pas corriger, avec
la raison. Distinct des bugs : une réserve est un défaut connu et assumé.

- **Réallocation pré-match à vacance de référence nulle** (M5, 04/10/2026) :
  elle n'ajoute que des minutes, et la calibration de l'ensemble des joueurs
  est rejetée (biais −0,55 pt) ; le segment où l'on parie reste calibré. Le
  suivi ★ / ✗ et l'affichage hors segment en héritent. Version symétrique à
  mesurer sur 2026-27.
- **Overround non mesurable** sur le marché DD (aucune cote « Non » à
  observer). Toute value calculée repose sur une marge supposée.
- **Les p-values de la thèse structurelle** (indépendance rejetée p = 0,037 ;
  copule non rejetée p = 0,253) viennent après une exploration extensive du
  même jeu de données, non pré-enregistrée : elles indiquent une direction,
  pas une preuve.
- **+2,20 min est mesuré sur des absences déduites du box score**, pas
  déclarées : il peut bouger dans les deux sens sur absences réelles.
- **`AVAILABILITY_P_PLAY["AVAILABLE"]` forcé à 0,91** (monotonie imposée
  au-dessus de PROBABLE) au lieu des 85,8 % mesurés : IC95 % des deux groupes
  presque jointifs, sans correction intra-joueur.
- **ECE au seuil (1,69 pt pour pts)** : `[?]` non consigné qu'elle ait été
  comparée à sa référence sous hypothèse nulle (règle 9).

## 7. Le risque principal

Le pipeline n'a jamais démontré qu'il gagne de l'argent, et ne peut pas le
faire avant plusieurs mois de mesure. La thèse structurelle ne produit aucun
pari ; si la thèse informationnelle échoue aussi, le projet n'a pas de sortie
exploitable. La tentation, face aux premières cotes, sera d'assouplir un seuil :
c'est ce que `docs/PRE_REGISTRATION_NBA.md` existe pour empêcher. Nouveau
depuis juillet (06/08/2026) : le KILL de l'Expérience 0 en WNBA, dont
l'implication pour la NBA n'est pas écrite (§4, n° 6).
