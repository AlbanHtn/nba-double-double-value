> **Copie publique.** L'original horodaté est dans le dépôt privé (commit
> f3ef9c1, 29/09/2026), qui l'a importé du dépôt d'origine où il a été gelé
> (commit 11ef673, 30/07/2026, tag `preregistration-gel-v1`). Seule retouche
> de cette copie : les montants en devise et la référence à des comptes
> d'opérateur sont retirés.

# 03 — PRÉ-ENREGISTREMENT

> **Document à geler.** Une fois complété et commité, il ne se modifie plus.
> Toute évolution se fait par **amendement daté en fin de fichier**, jamais par
> réécriture d'une règle existante.
>
> Statut : **GELÉ**
> Date de gel : 28/07/2026 · Commit de gel : voir tag git `preregistration-gel-v1`
> (posé sur le commit qui introduit cette ligne — `git show preregistration-gel-v1`)

---

## Pourquoi ce fichier existe

Le modèle est construit. Les premières cotes réelles arriveront en octobre. Entre les deux,
il y a un risque méthodologique qui a tué plus de systèmes de paris que n'importe quelle
erreur de code : **prendre les décisions après avoir vu les données.**

Le scénario concret, et il est probable : en octobre, le système ne sort presque aucun pari
(la thèse structurelle en produit déjà zéro sur données historiques). La tentation sera
d'abaisser le seuil de 2 points, d'élargir le segment cible au-delà de `big`, ou de
réinterpréter un CLV négatif comme du bruit. Chacun de ces gestes est défendable pris
isolément. Ensemble, ils transforment une étude en confirmation de ce qu'on espérait.

Le remède est simple et exigeant : **écrire les règles maintenant, pendant qu'on ignore
encore ce qu'elles produiront.**

Un bénéfice secondaire, non négligeable vu l'usage portfolio du dépôt : un pré-enregistrement
daté et commité avant l'exposition aux données est un objet que peu de candidats savent
produire, et qui se défend très bien en entretien.

---

## 1. Périmètre gelé

| Paramètre | Valeur | Justification |
|---|---|---|
| Marché | Double-double NBA, marché binaire Oui/Non | — |
| Segment cible | archétype `big`, minutes projetées 20-34 | seul segment dont le signal a survécu à cinq passes de validation (Exp0) |
| Côté joué | **Oui uniquement** (tranché le 28/07/2026, avant toute cote vue) | le modèle a été validé sur la détection du Oui ; sur le segment gelé, l'écart copule−indépendance est positif (+0,96 pt moyen) — le fondement mesuré du Non existe chez les `playmaker` (−0,21 pt), qui sont hors périmètre. Amendable après 200 paris papier. |
| Opérateurs | Winamax, Unibet, Betclic | |
| Exclusions | présaison, All-Star Game, matchs sans rapport d'absence exploitable | contextes de rotation non représentatifs |

Note sur le Non, pour mémoire : l'écart copule−indépendance change de **signe** selon
l'archétype (`big` +0,85, `playmaker` −0,21 sur la soirée test). Un book qui multiplie ses
marginales se trompe donc dans les deux sens — mais pas dans le même segment. Le Non ne
serait justifié que sur un périmètre (`playmaker`) où le modèle n'a jamais été validé.
D'où le choix du Oui seul pour la phase de mesure.

---

## 2. Règle de déclenchement

Un pari est déclenché si et seulement si **toutes** les conditions sont réunies :

1. Le joueur appartient au segment cible (`big`, minutes projetées ∈ [20, 34]).
2. `P(DD)_modèle − P(DD)_marché_dévigé_Shin ≥ 2,0 points`.
3. La cote proposée est ≥ `min_odds_for_value` calculée par `pricing`.
4. L'espérance par unité est strictement positive **après** marge.
5. Aucune donnée d'entrée manquante ou périmée (rapport d'absence du jour disponible,
   minutes projetées calculées, marginales du book relevées).

**Le seuil de 2,0 points ne bougera pas** avant la fin de la période de mesure définie au
§4. S'il doit changer ensuite, c'est par amendement daté, avec la justification et la date
à laquelle la décision a été prise.

**Dévigage : Shin, jamais proportionnel.** Écart mesuré entre les deux méthodes sur un
marché asymétrique réel : 2,7 points de probabilité — du même ordre que le seuil lui-même.

---

## 3. Mise

- **1 unité flat**, systématiquement, pendant toute la phase de mesure.
- Kelly est calculé à titre **diagnostique uniquement** et n'est jamais appliqué : il
  suppose l'edge connu avec certitude, ce qui est précisément ce qu'on cherche à établir.
- Aucun staking variable, aucune progression, aucune compensation de perte. Un staking
  variable mélangerait sélection et sizing et rendrait la mesure d'edge illisible.

---

## 4. Protocole de validation

| Phase | Durée / condition | Action |
|---|---|---|
| **Papier** | dès l'ouverture des marchés | Logging complet, **zéro mise réelle** |
| **Décision** | à **200 paris papier** | Lecture du CLV. Voir §5. |
| **Réel** | si et seulement si CLV positif à 200 paris | Première mise, 1u flat |
| **Revue** | à 300, puis 500 paris réels | Réévaluation, amendement possible |

**Le CLV est le KPI de pilotage. Le ROI est un KPI de reporting.**

Justification chiffrée : à cote 2,0, il faut ~4 400 paris pour distinguer un ROI de +3 % de
zéro (~13 000 à cote 3,5). Le CLV se lit sur 200-300 paris. Piloter au ROI sur cet horizon
reviendrait à piloter au bruit.

---

## 5. Critères d'arrêt — définis maintenant, appliqués sans discussion

| Déclencheur | Action |
|---|---|
| **CLV moyen ≤ 0 à 200 paris papier** | Aucune mise réelle. Retour à l'analyse ou arrêt. |
| **CLV moyen ≤ 0 à 300 paris réels** | Arrêt des mises. Le système ne bat pas la clôture. |
| **Drawdown de −40u** | **Arrêt immédiat des mises et audit.** Pas de réajustement de mise, pas de « on continue pour se refaire ». |
| **Moins de 20 paris déclenchés sur 6 semaines** | Le système ne produit pas assez pour être mesurable. Constat à acter, pas seuil à abaisser. |
| **Limitation imposée par un opérateur** | Consigner la date et le nombre de paris. C'est une donnée, pas un échec. |

Note sur le drawdown : avec un edge réel de 3 %, un drawdown de 30-40u a une probabilité
supérieure à 50 % sur 1 000 paris. **C'est un événement banal, pas un signal.** La règle
d'arrêt existe pour éviter d'y réagir émotionnellement, dans un sens comme dans l'autre.

---

## 6. Ce qui est interdit pendant la phase de mesure

- Modifier le seuil de 2,0 points.
- Élargir le segment cible au-delà de `big` 20-34 min.
- Ajouter un marché, un sport ou un opérateur.
- Retirer a posteriori un pari perdant du journal (« celui-là ne comptait pas »).
- Analyser le ROI par sous-segment pour y trouver une poche gagnante — c'est le biais de
  sélection que le rapport de projet 5A documentait déjà (§8.2.2 : « isoler a posteriori un
  sous-segment gagnant relèverait du biais de sélection »).
- Miser un montant non standard, ou taper systématiquement dans les secondes suivant
  l'ouverture d'une ligne — deux signatures qui accélèrent le plafonnement.

---

## 7. Ce qui est explicitement autorisé

- Corriger un **bug** avéré, documenté par un test. Un bug n'est pas un ajustement de
  stratégie. Consigner la date et l'effet sur les paris déjà loggés.
- Recalibrer `AVAILABILITY_P_PLAY` sur données réelles — c'était prévu avant la phase de
  mesure, `calibrate_p_play` est déjà écrit.
- Améliorer la précision des minutes projetées sans toucher aux règles de déclenchement.
- Arrêter le projet.

---

## 8. Prédictions enregistrées

Écrire ici ce qu'on **attend**, avant de le savoir. C'est ce qui permettra de distinguer
plus tard un modèle qui a marché d'un récit reconstruit après coup.

Confiances remplies le 28/07/2026, avant toute cote vue. Elles sont volontairement
honnêtes plutôt que confortables — la 4 et la 5 sont SOUS 50 % : la thèse structurelle
seule produit déjà zéro pari sur données historiques, et la plupart des systèmes de paris
échouent au CLV. Si ces prédictions se réalisent, c'est un signal ; si elles échouent,
c'était le scénario médian, pas une surprise à rationaliser.

| # | Prédiction | Confiance | Résultat |
|---|---|---|---|
| 1 | Le marché DD est proposé sur ≥ 5 joueurs par match chez au moins un opérateur | 80 % | `[À REMPLIR]` |
| 2 | L'overround du couple Oui/Non se situe entre 7 et 12 % | 60 % | `[À REMPLIR]` |
| 3 | Les marginales O/U 9.5 sont cotées sur les mêmes joueurs | 50 % | `[À REMPLIR]` |
| 4 | Le système déclenche entre 1 et 5 paris par soirée de 8+ matchs | 35 % | `[À REMPLIR]` |
| 5 | Le CLV moyen à 200 paris papier est positif | 35 % | `[À REMPLIR]` |
| 6 | Le branchement des absences déclarées fait monter `α` au-dessus de 0,095 | 70 % | `[À REMPLIR]` |

**Note sur la prédiction 6, ajoutée le 28/07/2026 après coup.** Une mesure postérieure à
l'écriture de cette confiance (journée du 12 avril, cf. `02_ETAT_ET_THESE.md` §5) montre
que les absences déclarées sont un sous-ensemble des absences déduites, avec une vacance
quasi identique (92,0 vs 93,6 min médians). Cela suggère un effet plus faible qu'annoncé.

**La confiance de 70 % n'est PAS révisée.** Elle a été écrite avant la mesure, et une
prédiction qu'on ajuste après avoir vu les données n'est plus une prédiction. Elle sera
scorée telle quelle, et cette note existe pour que le contexte soit lisible au moment du
score — pas pour amortir l'erreur.

---

## 9. Amendements

> Format : date · règle concernée · nature du changement · justification · ce qui était
> connu au moment de la décision.

**29/09/2026 · En-tête · Localisation de la preuve de gel · Note technique, aucune règle modifiée**

Le dépôt `DxD_algo` a été fusionné dans `DxD` le 29/09/2026 (cf.
`docs/DECISIONS.md`, 2026-09-23). Le tag `preregistration-gel-v1` n'a pas
été transféré : il reste dans l'historique de `DxD_algo_ARCHIVE`, conservé
en lecture seule pour cette raison. Dans `DxD`, ce fichier apparaît comme
ajouté le 29/09/2026 ; cette date n'est pas celle du gel.

- Commit de gel : `11ef673ae50be6ff6a56b9c76c259c6bdf7651f8`
- Date du commit : 2026-07-30 22:35:52 +0200
- Vérification : `git -C <DxD_algo_ARCHIVE> show preregistration-gel-v1`

L'en-tête indique une date de gel au 28/07/2026. La date vérifiable est
celle du commit, le 30/07/2026. Les deux sont antérieures à toute cote NBA
observée.

Ce qui était connu au moment de cette note : aucune cote NBA vue.

**01/10/2026 · §2, conditions 2 à 4, et paragraphe « Dévigage » · Remplacement du comparateur de marché, seuil de 2,0 points inchangé**

Nouveau texte de la condition 2 :

> 2. `P(DD)_modèle − 1 / cote_Oui ≥ 2,0 points`, soit `cote_Oui ≥ 1 / (P(DD)_modèle − 0,02)`.
>    L'écart se mesure contre la probabilité implicite **brute** de la cote
>    proposée, marge incluse, sans dévigage.

Les conditions 3 (`min_odds_for_value`) et 4 (espérance positive après marge)
sont absorbées par la nouvelle condition 2 : `P − 1/cote ≥ 0,02` implique
`P × cote > 1`, donc une espérance strictement positive à la cote réelle. Elles
restent vérifiées et journalisées, mais ne peuvent plus échouer seules. Le
paragraphe « Dévigage : Shin, jamais proportionnel » ne s'applique pas à ce
marché.

Justification : la règle gelée est **inapplicable**, pas trop stricte. Winamax
n'affiche jamais de cote « Non » sur le marché double-double (confirmé sur relevé
réel le 06/08/2026, structurel au produit, même opérateur en NBA) : `P(DD)` dévigée
Shin n'est pas calculable. La première rédaction de cet amendement (23/09/2026)
proposait `cote ≥ min_odds_for_value` à l'overround le plus défavorable de la grille
supposée ; vérifié sur le code le 01/10/2026, `min_odds_for_value` renvoie
exactement `1 / P(DD)_modèle` sur toute la grille (la contrainte d'edge ne mord
jamais, seule l'espérance commande), ce qui aurait **supprimé** le seuil de
2,0 points tout en affirmant le conserver. La probabilité implicite brute est
observable sur un seul prix, ne dépend d'aucune hypothèse d'overround et est plus
exigeante que le marché dévigé, puisque la marge y reste incluse. Exemple :
`P = 0,30` exige une cote ≥ 3,57, contre 3,33 pour la seule espérance positive.

Conséquence assumée : la prédiction 2 du §8 (overround Oui/Non entre 7 et 12 %)
n'est pas mesurable sur ce produit. Elle n'est pas révisée ; elle sera consignée
comme non scorable.

Ce qui était connu au moment de la décision : aucune cote NBA vue ; le marché à
un seul prix (06/08/2026) ; le comportement de `min_odds_for_value` vérifié le
01/10/2026.

**01/10/2026 · §4 et §5 · Le CLV cesse d'être le KPI de pilotage et le critère d'arrêt**

Nouveau texte (§4, lignes « Décision » et « Réel », et phrase sur le KPI) :

> À **200 paris papier**, test de calibration des `P(DD)_modèle` des paris
> déclenchés contre leur issue réelle, par
> `analysis.calibration.calibration_test` (ECE comparée à sa distribution sous
> calibration parfaite, 10 bandes, 400 simulations), jamais contre zéro. Passage
> au réel si et seulement si la calibration **n'est pas rejetée** au seuil
> `p ≥ 0,05`. Le ROI reste un KPI de reporting, jamais de pilotage.

Nouveau texte (§5, deux premières lignes) :

> | **Calibration rejetée (p < 0,05) à 200 paris papier** | Aucune mise réelle. Retour à l'analyse ou arrêt. |
> | **Calibration rejetée (p < 0,05) à 300 paris réels** | Arrêt des mises. |

Le drawdown de −40u, le seuil de 20 paris sur 6 semaines et la ligne
« limitation par un opérateur » sont inchangés.

Justification : les cotes DD bougent quasi uniquement aux mises à jour du rapport
d'absence ; la clôture ne bouge presque pas et le CLV ne mesure rien
(`docs/DECISIONS.md`, 2026-08-08, raisonnement WNBA valable à l'identique : même
opérateur, même produit). **Affaiblissement réel du protocole, assumé** : une
calibration non rejetée sur 200 paris ne prouve ni un edge ni un modèle juste
(le test laisse passer des erreurs de l'ordre du point de probabilité à cette
taille), et aucun substitut au CLV n'est aussi rapide à lire. Le relevé du
mouvement de ligne après le rapport de 17h ET, envisagé, n'est **pas** inscrit :
il est manuel, et une règle gelée qu'on ne tient pas vaut moins que pas de règle.
Il pourra l'être par un amendement ultérieur, avant tout résultat vu.

Conséquence assumée : la prédiction 5 du §8 (CLV positif à 200 paris papier)
n'est pas révisée ; elle sera scorée si le CLV peut être relevé, sinon consignée
comme non scorable.

Ce qui était connu au moment de la décision : aucune cote NBA vue ; la décision
WNBA du 08/08/2026 ; l'absence de substitut au CLV aussi rapide à lire.

**03/10/2026 · §2 condition 2, §4 et §5 · Pari remboursé si le joueur ne joue pas ; test directionnel ajouté à la règle d'arrêt**

*1. Joueur qui ne joue pas.* Chez Winamax, un pari double-double sur un joueur
qui ne foule pas le terrain est **remboursé** (confirmé par l'auteur le
03/10/2026). En conséquence :

> - la probabilité comparée à la cote dans la condition 2 est
>   `P(DD | joue)_modèle`, et non `P(DD)` toutes issues confondues :
>   `cote_Oui ≥ 1 / (P(DD | joue) − 0,02)`. Seuil de 2,0 points inchangé ;
> - un pari remboursé n'entre ni dans le compte des 200 paris papier ou des
>   300 paris réels, ni dans les tests de calibration du §4 et du §5 : ils
>   portent sur les paris dont le joueur a joué, avec `P(DD | joue)` ;
> - même règle pour le suivi par joueur (marqueurs ★ / ✗) : un joueur absent
>   n'y compte plus pour DD = 0, il en est exclu.

Justification : un pari remboursé n'a ni gain ni perte ; son espérance ne
dépend que du cas où le joueur joue. Le `P(DD)` du modèle intégrait `P(joue)`
(minutes nulles si le joueur ne joue pas), ce qui sous-estimait la value des
joueurs incertains et mêlait au test de calibration des issues qui ne
comptent pas.

*2. Règle d'arrêt.* Aux jalons du §4 et du §5 (200 paris papier, 300 paris
réels), la calibration est rejetée si `calibration_test` donne `p < 0,05`
**ou** si `z = Σ(y − p) / √Σ p(1 − p) ≤ −1,96`, c'est-à-dire si le modèle
surestime P(DD | joue) de façon détectable. Mêmes conséquences qu'à
l'amendement du 01/10/2026 (pas de passage au réel, ou arrêt).

Justification : l'audit du 03/10/2026 (`docs/AUDIT_2026-10.md`, constat C8,
annexe D.2) montre qu'à 200 paris l'ECE seule détecte un biais de +3 pt une
fois sur 10 et un biais de +5,5 pt une fois sur 5 ; la phrase de l'amendement
du 01/10 selon laquelle le test « laisse passer des erreurs de l'ordre du
point » en surestimait donc le pouvoir. Le test directionnel vise le mode
d'échec le plus probable (surestimation, qui fabrique des paris déclenchés) ;
puissance estimée d'environ 40 % à +5,5 pt et 200 paris. Elle reste faible :
**ne pas lire une calibration non rejetée comme une preuve d'edge.** Risque de
premier ordre des deux tests réunis : au plus 7,5 % sous calibration parfaite
(5 % pour l'ECE, 2,5 % pour le test unilatéral).

Ce qui était connu au moment de la décision : aucune cote NBA vue ; audit du
03/10/2026 ; règle de remboursement confirmée par l'auteur le 03/10/2026.
