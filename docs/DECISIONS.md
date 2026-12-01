# DECISIONS — journal daté des arbitrages

> Une ligne par décision qui change la méthode, le périmètre ou un paramètre
> structurant. **Append-only** : une décision ancienne ne se réécrit pas, elle
> se remplace par une nouvelle ligne qui dit ce qu'elle annule.
>
> Une décision prise en conversation et absente d'ici n'existe pas.
>
> Format : date · portée · décision · raison · ce qui était connu au moment
> de la décision.
>
> Portée : `NBA`, `WNBA`, ou `LES DEUX`.

---

## 2026-07-28 · NBA · Côté joué : Oui uniquement

Le modèle a été validé sur la détection du Oui ; sur le segment gelé, l'écart
copule−indépendance est positif (+0,96 pt moyen). Le fondement mesuré du Non
existe chez les `playmaker` (−0,21 pt), hors périmètre.
**Connu alors** : aucune cote réelle vue. Amendable après 200 paris papier.

## 2026-07-28 · NBA · Gel du pré-enregistrement

Écrire les règles avant de savoir ce qu'elles produiront. Tag git
`preregistration-gel-v1`.
**Connu alors** : la thèse structurelle produit déjà zéro pari sur données
historiques ; le risque était d'assouplir les seuils après avoir vu octobre.

## 2026-07-28 · NBA · CLV en KPI de pilotage, ROI en KPI de reporting

À cote 2,0 il faut environ 4 400 paris pour distinguer un ROI de +3 % de zéro ;
le CLV se lit sur 200-300 paris.
**Connu alors** : aucune observation du comportement réel des cotes DD.
→ *Partiellement annulée le 2026-08-08 côté WNBA, voir plus bas. Amendement NBA
requis avant octobre.*

## 2026-07-28 · NBA · Trois prescriptions abandonnées après mesure

Taux par possession plutôt que per-36 (gain 0,45 % de RMSE, prédictions
corrélées à 0,996), ajustement rebonds adverse (dégrade la calibration au
seuil), modèle compositionnel FGA→FG→3P→FT (inutile). **Ne pas ressusciter.**
**Connu alors** : chacune était théoriquement plausible avant mesure.

## 2026-08-05 · WNBA · Création d'un dépôt WNBA par portage

S'entraîner à l'exécution sur la fin de saison WNBA pendant que la NBA est à
l'arrêt.
**Connu alors** : `nba_api` sert la WNBA depuis le même client, le rapport
d'absence existe au même format, 12/12 suites passent sur le code porté.
→ *Annulée le 2026-09-23 : fusion en un seul dépôt.*

## 2026-08-06 · LES DEUX · Le marché DD n'a qu'un seul prix

Winamax n'affiche jamais de cote « Non ». Structurel au produit, même opérateur
en NBA. Conséquence : `pricing.value.evaluate()` (dévigage Shin) inutilisable,
`min_odds_for_value()` / `odds_threshold_grid()` à la place.
**Connu alors** : confirmé par l'auteur sur relevé réel, pas un trou de collecte.
L'overround réel reste non mesurable par dévigage.

## 2026-08-06 · WNBA · Kill-switch Expérience 0 : KILL accepté

Delta conditionnel aux minutes +1,01 pt, sous le seuil de 1,5 pt ; 81,3 % du
delta brut expliqué par les minutes seules.
**Connu alors** : réserve de calibration sur `pc_pts` non résolue (ECE 1,55 pt
contre référence 0,74 ± 0,18). Le KILL tient **avec** cette réserve acceptée,
pas résolue.

## 2026-08-06 · LES DEUX · Prior de shrinkage groupé par bande d'usage

`SHRINKAGE_USAGE_BANDS = 5` remplace le groupement par archétype seul, qui
tirait les faibles usages vers le haut (+3,5 pt au décile bas, −2,4 pt au
décile haut).
**Connu alors** : le correctif ne bouge ni le verdict Exp0 ni l'ECE agrégée de
`pc_pts` — il traite une fraction annexe du problème, pas la cause principale.

## 2026-08-06 · WNBA · Un seul palier de récence, contre la demande initiale

Deux paliers demandés, les deux implémentés et balayés : le mélange fait
systématiquement moins bien (RMSE 6,638 contre 6,494 pour le meilleur
mono-palier). Le palier long dilue le signal.
**Connu alors** : balayage sur les minutes, saison 2025, 5 183 lignes.

## 2026-08-06 · WNBA · Horloge calendaire d'équipe pour la récence

`recency.weighted_sums` mesure l'écart en rang de match **d'équipe**
(`team_game_idx`), pas en rang de ligne jouée : une joueuse qui saute des
matchs porte une information invisible autrement.
**Connu alors** : demande explicite de l'auteur, jamais mesuré contre l'alternative.

## 2026-08-08 · WNBA · Abandon du CLV comme objectif

Les cotes DD bougent quasi uniquement sur les mises à jour du rapport
d'absence ; l'algorithme de pricing de ce marché est jugé peu réactif en
continu. Le gisement est l'angle mort, pas le CLV. La vue `bet_clv` reste au
schéma, inutilisée. **Ne pas rouvrir sans demande de l'auteur.**
**Connu alors** : raisonnement de l'auteur sur la structure du marché, pas une
mesure. Le raisonnement vaut aussi pour la NBA (même opérateur) → amendement
NBA requis.

## 2026-08-08 · WNBA · `FORM_HALF_LIFE_RATES = 3.5`, non validé par le RMSE

Assumé : une demi-vie courte dégrade la prédiction moyenne des taux, mais
l'objectif n'est pas le cas typique — c'est de repérer les cas rares où une
joueuse gagne temps de jeu et production plus vite que le book ne l'intègre.
**Connu alors** : `sweep_form_rates.py` montrait la dégradation du RMSE moyen.
Bascule d'objectif assumée, à suivre via `slate_prediction`.

## 2026-08-08 · WNBA · Signal de décrochage explicite

Colonnes `taux_dd_saison` et `decrochage` ; la fenêtre d'affichage inclut
toujours les décrochages, quel que soit le P(DD) absolu. Corrige un cas réel
(joueuse value mais invisible sous le seuil d'affichage).
**Connu alors** : non backtesté, aucune vérité connue disponible pour
« cette joueuse a décroché ». La marginale `pts` mal calibrée aux extrêmes
d'usage peut produire de faux décrochages.

## 2026-08-16 · WNBA · Décomposition par catégorie au rapport

`p_pts` / `p_reb` / `p_ast` puis `pred_*` (compteurs attendus) exposés dans
`slate_prediction` et le rapport pré-match, pour rendre lisible quelle
catégorie porte le P(DD).
**Connu alors** : ces marginales étaient déjà calculées en interne, jamais
affichées.

## 2026-09-23 · LES DEUX · Fusion en un seul dépôt `DxD`

La ligue devient un paramètre (`DDVALUE_LEAGUE`). Le code de référence est
celui de la WNBA, plus avancé de six briques. `DxD_algo` est archivé en
lecture seule.
**Connu alors** : `DxD_algo` ne sait pas produire de liste pré-match ; les
règles d'ingénierie des deux dépôts (document privé) avaient déjà divergé.

## 2026-09-23 · LES DEUX · Marqueur ★ de suivi par joueur, diagnostique seul

Un joueur sur lequel le modèle s'est montré bien calibré est marqué dans les
rapports. Le marqueur n'entre dans aucun calcul et ne filtre aucun pari.
**Connu alors** : le pré-enregistrement §6 interdit d'analyser le rendement par
sous-segment pour y trouver une poche gagnante. Lire la calibration est
légitime ; sélectionner sur cette base ne l'est pas.

## 2026-09-29 · WNBA · Bandes d'usage du shrinkage : WNBA seulement

Corrige la portée de la ligne du 2026-08-06 « Prior de shrinkage groupé par
bande d'usage », marquée `LES DEUX` par erreur : le correctif a été mesuré et
appliqué sur la WNBA seule. Côté NBA, le prior reste groupé par archétype,
comme dans `DxD_algo`, jusqu'à une mesure NBA qui justifie le changement,
avec sa propre ligne ici. Même règle pour les autres mécanismes nés côté WNBA
(décroissance de récence des taux, forme récente) : la migration est un
refactor pur, chacun sera testé sur NBA après, un par un.
**Connu alors** : le code NBA n'a jamais eu `SHRINKAGE_USAGE_BANDS` ; les
rapports `reports/nba/exp0_*` ont été produits avec le prior par archétype.

## 2026-10-01 · NBA · Condition 2 : edge contre la probabilité implicite brute

Amendement au §9 de `PRE_REGISTRATION_NBA.md` (commit `130e19c`) : un pari
exige `cote_Oui ≥ 1 / (P(DD)_modèle − 0,02)`. Le seuil de 2,0 pt est conservé,
mesuré contre `1/cote` marge incluse, sans dévigage ni hypothèse d'overround.
Écarte la rédaction du 23/09 (`min_odds_for_value` à l'overround le plus
défavorable), qui revenait à `cote ≥ 1/P` et supprimait le seuil.
**Connu alors** : aucune cote NBA vue ; marché à un seul prix (06/08) ;
`min_odds_for_value` renvoie `1/P` sur toute la grille, vérifié le 01/10.
Annule la partie « Shin » de la règle de déclenchement pour ce marché.

## 2026-10-01 · NBA · Calibration à la place du CLV pour piloter et arrêter

Amendement au §9 (commit `130e19c`) : à 200 paris papier et à 300 paris réels,
`calibration_test` sur les paris déclenchés ; rejet si `p < 0,05` → pas de
passage au réel, ou arrêt. Le ROI reste un KPI de reporting. Le relevé du
mouvement de ligne après le rapport de 17h ET n'est pas inscrit, faute d'être
tenable à la main. Remplace pour la NBA la ligne du 2026-07-28 « CLV en KPI de
pilotage », comme l'avait fait la décision WNBA du 2026-08-08.
**Connu alors** : aucune cote NBA vue ; affaiblissement du protocole assumé
(200 paris ne prouvent ni edge ni calibration fine, aucun substitut au CLV
aussi rapide à lire).

## 2026-10-01 · LES DEUX · Même règle de value dans la liste pré-match et le journal

`run_slate_pregame.py` (NBA et WNBA) et `journal.py` calculent la cote mini par
`pricing.value.cote_mini_prix_unique` : `cote ≥ 1/(P − 0,02)`, value si
`cote carte ≥ cote mini`. Avant, la liste prenait `min_odds_for_value` à
l'overround le plus dur de la grille, soit en pratique `cote > 1/P` : le seuil de
2 pt (`VALUE_THRESHOLD_PP`, commun aux deux ligues) annoncé n'y était jamais
appliqué. Même défaut des deux côtés, pas un mécanisme propre à une ligue.
Le journal n'exige plus de cote Non.
**Connu alors** : aucune cote NBA vue ; les lignes WNBA déjà en base
(`slate_prediction`, août 2026) gardent leur `is_value` calculé avec l'ancienne
règle — à lire comme tel dans `bilan_historique.txt`.

## 2026-10-01 · LES DEUX · Sortie d'Exp0 déterministe, comparaison au bit près

`db.load_player_games` trie désormais ses lignes (`ORDER BY player_id,
game_date, game_id`) : la jointure DuckDB parallèle renvoyait un ordre variable,
d'où des sorties `exp0` différentes au 16ᵉ chiffre et dans l'ordre des lignes
d'un lancement à l'autre. Deux lancements à graines de hash différentes sont
maintenant identiques octet pour octet (NBA et WNBA), et conformes à la
référence d'avant correctif à rtol 1e-9. Les comparaisons de non-régression
redeviennent « au bit près » ; la tolérance utilisée pendant la migration
n'est plus nécessaire.
**Connu alors** : cause isolée en comparant deux lancements au même code et à
la même base ; les rapports `minutes_*` et `exp0_followup`/`big_refit` restent
identiques octet pour octet à `DxD_algo`.

## 2026-10-01 · LES DEUX · Le KILL Exp0 WNBA ne remet pas en cause la thèse NBA

Le GO NBA n'a jamais reposé sur la population pertinente entière : côté NBA
aussi, le delta conditionnel agrégé est sous le seuil (+1,48 pt pour 1,5,
`reports/nba/exp0_verdict.json`). Il repose sur le segment `big` : +3,34 pt,
IC95 % bootstrap [+2,57 ; +4,09], n = 5 532 (`exp0_big_refit_report.txt`).
La WNBA reproduit ce motif : agrégat sous le seuil (+1,14 pt au 29/09), segment
`big` à +2,14 pt mais SE binomiale 1,36 sur n = 1 171 — non concluant, et la
SE sous-estime l'incertitude (pas de bootstrap par grappe joueuse-saison).
Conclusion : aucune conséquence sur la thèse ni sur le périmètre NBA ; pas de
contradiction entre les deux ligues, pas de confirmation non plus. Rappel :
la thèse structurelle seule ne produit déjà aucun pari en NBA (0/66, 12/04).
**Connu alors** : aucune cote NBA vue ; mesures WNBA du 06/08 et du 29/09.

## 2026-10-01 · LES DEUX · Critère du marqueur ★, et marqueur ✗

Précise la ligne du 2026-09-23. Par ligue, sur **toutes** les évaluations
résolues d'un joueur dans `slate_prediction` (toutes saisons et versions du
modèle, joueur absent compris : `dd_reel = 0`, P(DD) intègre déjà P(joue)) :
`écart = moyenne(dd_reel − p_dd)` et `z = Σ(dd_reel − p_dd) / √Σ p_dd(1 − p_dd)`,
variance exacte sous calibration parfaite (Poisson-binomiale), sans bootstrap.
- **★** si `n ≥ 25` et `|z| < 1,96` : *aucun biais détectable*, pas « bien
  calibré ». À n = 25 et P ≈ 0,2, n'écarte que les biais de plus de ~16 pt.
- **✗** si `n ≥ 25` et `|z| ≥ 1,96` : biais détecté. Environ 5 % des joueurs
  l'obtiennent par pur hasard (≈ 2-3 sur 50) — à rappeler dans le rapport.
- Rien sous 25 évaluations.
Les deux marqueurs sont **informatifs** : ils n'entrent dans aucun calcul et ne
filtrent aucun pari (`PRE_REGISTRATION_NBA.md` §6). Seuils dans `config.py`
(méthodologiques, communs aux deux ligues).
**Connu alors** : WNBA, 148 évaluations sur 50 joueuses, 5 au plus par
joueuse ; NBA, aucune avant la saison régulière. Un ★ « bien calibré » au
sens strict exigerait ~60 évaluations (±10 pt), soit une saison.

## 2026-10-03 · LES DEUX · Saison d'une soirée à venir : calendrier, pas dernier match en base

`pipeline.predict_pregame_slate` prend par défaut la saison de la date selon
le calendrier du profil (`SEASON_START_MONTH`, `config.saison_de`) et refuse
une date dont la saison est absente de `SEASONS`. Avant : la saison du dernier
match en base, soit 2025-26 le soir d'ouverture de 2026-27 (et chaque soir tant
qu'aucune ligne 2026-27 n'est ingérée) : baseline sur les ~3 derniers matchs
d'avril, archétype 2024-25 (audit 2026-10, C4, M2). Une saison sans match
encore en base retombe désormais sur le prior de la saison précédente
(minutes, dispersion, archétype). Bug corrigé, autorisé par
`PRE_REGISTRATION_NBA.md` §7 ; aucun pari loggé n'est concerné.
**Connu alors** : aucune cote NBA vue ; vérifié sur données synthétiques
(`test_pregame_synthetic.py` §7-8), jamais sur la base réelle.

## 2026-10-03 · LES DEUX · Le journal vérifie le P(DD) de la liste pré-match, à l'heure du pari

`journal.evaluer_pari` (donc `log_bet.py`) ne recalcule plus P(DD) par
`pipeline.predict_slate`, qui exige le box score du soir : il relit la ligne
de `slate_prediction` écrite par `run_slate_pregame.py` pour ce joueur ce
soir-là, et confronte CE chiffre à §2. Condition 5 vérifiée à `placed_at`
(heure locale, `config.FUSEAU_LOCAL`, convertie vers l'heure du rapport,
`INJURY_REPORT_TZ`) : liste calculée avant le pari, au moins une version du
rapport publiée, statut du joueur inchangé depuis la liste ; une version
publiée après le pari n'entre jamais en compte. `bet.game_ref` porte
l'identifiant pré-match du pipeline, `bet.model_version` celle de la liste.
Avant : impossible de loguer avant le match, et `p_model` d'un autre modèle,
nourri de rapports postérieurs au pari (audit 2026-10, C5, M3). Procédure :
lancer la liste AVANT de parier. Ajout d'une colonne « seg » à la liste
(C16). Bug d'instrument corrigé, autorisé par §7 ; aucun pari loggé.
**Connu alors** : aucune cote NBA vue ; vérifié sur données synthétiques
(`test_journal_synthetic.py` §2-3) et sur une base synthétique de bout en bout
(liste puis `log_bet verifier`), jamais sur la base réelle. Le contrôle de
statut ne regarde que le joueur : suffisant tant que la réallocation n'est pas
branchée dans le chemin pré-match.

## 2026-10-03 · LES DEUX · M2 et M3 validés sur données réelles

Après fusion de la PR #1 : 16/16 sous `nba` et `wnba` ; rapports NBA 19/19 et
WNBA identiques octet pour octet aux références ; liste WNBA du 16/08 recalculée
par `run_slate_pregame.py` (copie de base) : 16 P(DD) identiques au bit près à
ceux du 17/08 (seul `is_value` change pour 2 joueuses, effet attendu de la règle
des 2 pt du 01/10) ; `log_bet verifier` relit bien le P(DD) de la liste.
**Connu alors** : M2 ne change rien en cours de saison ; son effet (saison sans
match en base) reste testé en synthétique seulement, jusqu'au 1er soir 2026-27.

## 2026-10-03 · NBA · 2026-27 ajoutée à `SEASONS`, tâches au premier match

`leagues/nba.py` : `SEASONS` reçoit 2026-27 dès maintenant, la liste pré-match
refusant toute soirée hors `SEASONS` depuis M2. `ingest_season` renvoie zéro
ligne sans erreur pour une saison pas encore commencée (vérifié en synthétique
et sur `nba_api` réel le 03/10). `DDValue-Matin` et `DDValue-Gabarit` restent
désactivées jusqu'au premier soir de saison régulière : actives plus tôt, elles
produiraient des gabarits de présaison, exclue du pré-enregistrement (§1).
`MINUTES_FIT_SEASON` / `MINUTES_TEST_SEASON` inchangés (backtests).
**Connu alors** : présaison commencée le 03/10 ; aucune cote NBA vue.

## 2026-10-03 · LES DEUX · Pari remboursé si le joueur ne joue pas : P(DD | joue)

Amendement au §9 de `PRE_REGISTRATION_NBA.md`. Winamax rembourse un pari DD sur
un joueur qui ne joue pas (confirmé par l'auteur le 03/10/2026). La règle de value
compare donc la cote à `P(DD | joue)` : `cote ≥ 1/(P(DD | joue) − 0,02)`, liste
pré-match et journal, les deux ligues. Les paris remboursés sortent des comptes
de 200 / 300 paris et des tests de calibration ; les absents sortent du suivi
★ / ✗ (annule, sur ce point, la ligne du 2026-10-01 qui les comptait DD = 0).
**Connu alors** : aucune cote NBA vue ; le `P(DD)` du modèle intégrait `P(joue)`
et sous-estimait donc la value des joueurs incertains.

## 2026-10-03 · NBA · Test directionnel ajouté à la règle d'arrêt

Amendement au §9 : aux jalons de 200 paris papier et 300 paris réels, rejet si
`calibration_test` donne `p < 0,05` **ou** `z = Σ(y − p)/√Σp(1 − p) ≤ −1,96`
(surestimation détectable). Puissance toujours faible (~40 % à +5,5 pt, 200
paris) : une calibration non rejetée ne prouve pas un edge.
**Connu alors** : aucune cote NBA vue ; audit du 03/10 (C8) : l'ECE seule
détecte +3 pt une fois sur 10.

## 2026-10-04 · NBA · M1 : FORM_* hérités de la WNBA rejetés, mémoire longue en production

Backtest du chemin pré-match sur 2025-26 (`scripts/run_pregame_backtest.py`,
`reports/nba/pregame_backtest_report.txt`), critères fixés avant lancement
(audit 2026-10, M1), 164 soirées, P(DD | joue), roster connu d'avance :
- D1, segment big 20-34, matchs 1-15 : bras (a) FORM_* WNBA, biais P − y
  **+3,25 pt** [+0,14 ; +6,15] → rejeté ; bras (b) mémoire longue, +1,75 pt
  [−1,60 ; +4,80], ECE p = 0,97 ;
- D2, joueur-soirs où la forme pousse P de +2 pt (n = 1 296) : surestimation
  **+4,81 pt** [+3,11 ; +6,70] → le signal de forme est du bruit en NBA ;
- reste de la saison : (a) +1,72 pt, ECE p = 0,010 ; (b) −0,14 pt, p = 0,92.
Décision prévue : bras (b) en production. `leagues/nba.py` : FORM_HALF_LIFE_SHORT
15, FORM_PRIOR_WEIGHT_GAMES 10, FORM_HALF_LIFE_RATES 1e9 (quasi cumulé),
FORM_PRESENCE_SIGMA_BOOST 0 ; reproduit le bras mesuré au bit près. Autorisé
par §7 (précision des minutes). La WNBA garde ses valeurs (mesurées sur la
WNBA, objectif décrochage, décision du 2026-08-08).
**Connu alors** : aucune cote NBA vue. Le signal de « décrochage » de la liste
NBA devient rare : il reposait sur cette forme courte. Début de saison du bras
(b) non significatif mais IC jusqu'à +4,8 pt : à surveiller dès les premiers
bilans.

## 2026-10-04 · NBA · M5 étape 1 : la production rate l'absence d'un titulaire

Le critère de l'audit pour M5 (« le biais baisse ») est dégénéré : ajouter des
minutes fait monter P, donc baisser `y − P`, même sans manque à combler.
Remplacé, avant mesure, par deux étapes : (1) mesurer s'il y a un manque ;
(2) seulement alors, backtest avec et sans réallocation, adoption si l'écart
se réduit en valeur absolue (IC par grappe excluant 0) sans casser la
calibration du segment.
Étape 1 (`scripts/run_realloc_besoin.py`, `reports/nba/realloc_besoin_report.txt`),
P de production (bras b de M1), 2025-26, titulaire de rotation déclaré
OUT/DOUBTFUL, ≥ 26 min de moyenne avant, même archétype N−1 :
- joueur-soirs signalés (n = 6 004) : `y − P` = **+1,23 pt** [+0,65 ; +1,84],
  ECE p = 0,000 ; minutes prévues − réelles −1,41 ;
- même cas, segment big 20-34 (n = 155) : **+5,00 pt** [+0,13 ; +10,54] ;
- ensemble : −0,35 pt [−0,70 ; −0,03].
Manque d'information établi : première base mesurée, sur la production, de la
thèse informationnelle. Étape 2 suspendue à la décision de l'auteur (coût : branche
pré-match à construire ; gain partiel attendu, α = 0,156 ne récupère qu'un
tiers des minutes manquées d'après `reallocation_report.txt`).
**Connu alors** : aucune cote NBA vue ; absences = dernière version déclarée du
jour ; joueurs ayant joué seulement. `rotation_membres` numérote les matchs par
équipe toutes saisons confondues (règle « le regroupement par équipe inclut la
saison » enfreinte) : contourné ici en passant une seule saison ; à corriger
dans le module avant tout branchement.

## 2026-10-04 · NBA · M5 étape 2 : protocole fixé avant mesure

Choix de l'auteur : brancher et mesurer. Fixé AVANT le calcul :
- branche `PREGAME_REALLOCATION` (profils, coupée tant que non adoptée) :
  absents = membres de rotation (saison en cours, avant ce soir) déclarés
  OUT/DOUBTFUL ; vacance de référence NULLE (absences déclarées filtrées par
  la rotation : un blessé long sort de la rotation, ce qui borne le double
  comptage) ; α = 0,156, β = 2, « marge », calibrés sur 2024-25 (hors
  échantillon) ; répartition d'`apply_reallocation` inchangée ;
- préalable corrigé : `rotation_membres` compte désormais sa fenêtre dans la
  saison (bug, autorisé par §7) ;
- critère : sur les joueur-soirs signalés (définition de l'étape 1), adoption
  si la réduction d'écart absolu |y − P_prod| − |y − P_r| a un IC95 % apparié
  par grappe joueur de borne basse > 0, ET si `calibration_test` sur le
  segment big 20-34, toute la saison, ne rejette pas le bras r (p ≥ 0,05).
  Sans dépassement possible, cette réduction vaut le déplacement moyen de P
  (IC de largeur nulle) : la protection contre un faux gain est le biais de
  l'étape 1 (+1,23 pt, borne basse +0,65) et la condition sur le segment.

## 2026-10-04 · NBA · M5 étape 2 : réallocation pré-match adoptée, avec réserve

Backtest avec / sans sur 2025-26 (`reports/nba/realloc_backtest_report.txt`),
critère fixé avant mesure :
- joueur-soirs signalés (n = 6 004) : y − P +1,23 -> **+0,86 pt**, réduction
  +0,37 pt [+0,33 ; +0,42] ; minutes manquées +1,41 -> +0,43 ;
- signalés du segment (n = 184) : +7,52 -> +5,88 pt ;
- segment entier, bras r : calibration non rejetée (p = 0,48), biais −0,46 pt
  [−2,13 ; +1,30].
Critère rempli -> `PREGAME_REALLOCATION = True` (NBA) ; production vérifiée
identique au bit près au bras mesuré sur 3 soirées.
**Réserve, hors critère, constatée après coup** : sur l'ENSEMBLE des joueurs,
la calibration se dégrade (ECE p 0,060 -> 0,005, biais −0,35 -> −0,55 pt). La
vacance de référence nulle n'ajoute que des minutes : les joueurs touchés mais
non signalés passent de −0,34 à −0,76 min ; et les soirs sans absence déclarée,
la production surestimait déjà les minutes de 1,56. La conception d'origine du
module était symétrique (vacance de référence, excès négatif possible). Choix
de l'auteur : adopter selon le critère pré-enregistré (la population où l'on parie
est calibrée), et mesurer la version symétrique **hors échantillon sur
2026-27**, avec M4, plutôt que de refaire un second essai sur 2025-26.
**Connu alors** : aucune cote NBA vue. Le chiffrage « 9 pour 1 » de la thèse
informationnelle reste non confirmé ; ce qui est mesuré : +1,2 pt manqués sur
les signalés, dont un tiers récupéré.

## 2026-10-11 · LES DEUX · Base de référence historique : couche de diagnostic

Base des game logs historiques (NBA 2015-16 → 2025-26, WNBA 2020 → 2026) et
projection « stats et DD% du joueur à X minutes ». Décisions de l'auteur :
- **stockage séparé** `data/<ligue>/reference.duckdb`, alimenté par
  l'ingestion existante (`ingest_season`, même endpoint) : jamais dans
  `ddvalue.duckdb`, dont la production lit toutes les saisons (priors K, pace,
  calibration des marginales) — y ajouter 2015-16 à 2022-23 changerait les
  P(DD) en silence ;
- **usage diagnostic seulement**, comme le ★ : la comparaison algo / historique
  n'écarte ni ne déclenche aucun pari (`PRE_REGISTRATION_NBA.md` §6) ; un gros
  écart déclenche un audit du modèle (règle 3) ;
- **référence comparable** : DD% historique pondéré par la distribution de
  minutes de l'algo N(minutes projetées, σ) ; fenêtre ±4 min et logit gardés,
  libellés « à minutes réalisées » (non comparables directement ; biais
  attendu vers le haut en moyenne, raisonné, non mesuré).
**Connu alors** : `project` testé hors dépôt seulement ; test à verser au dépôt.

## 2026-10-11 · LES DEUX · Le DD Winamax compte STL et BLK : écart de définition

Confirmé par l'auteur : le marché DD de Winamax suit la définition officielle
(2 catégories parmi PTS, REB, AST, STL, BLK ≥ 10). Le modèle (`DD_THRESHOLD`,
`CATEGORIES` = pts/reb/ast) et les issues de tous les backtests et bilans
(M1, M5, suivi ★ / ✗) utilisent la définition étroite. Le P(DD) du modèle
sous-estime donc le vrai P(DD) Winamax ; écart probablement faible (10 contres
ou 10 interceptions sont rares), non mesuré. **À mesurer d'abord** sur la base
de référence (part des DD officiels sans DD étroit, par segment) ; aucune
modification du modèle avant mesure. Les paris eux-mêmes sont réglés par
Winamax (résultat saisi à la main), donc corrects.

## 2026-10-11 · LES DEUX · Définition du DD : écart mesuré négligeable, modèle inchangé

Mesuré sur la base de référence (`reference.duckdb`) : DD officiel (avec STL,
BLK) sans DD étroit (PTS/REB/AST) = 0 ou 1 match par saison NBA de 2015-16 à
2025-26, sur ~2 000 DD par saison (≤ 0,05 %) ; 0 en WNBA (2020-2026). Le
modèle garde la définition étroite ; l'écart avec le règlement Winamax est
négligeable. Base validée au passage contre l'endpoint officiel
`LeagueDashPlayerStats` (2023-24, 2024-25) : 0 écart joueur par joueur sur
les matchs joués, les DD officiels et les triple-doubles (Sabonis 77 et 61,
Jokić 68 et 59) ; matchs joués et triple-doubles conformes à
Basketball-Reference (qui ne publie pas les DD gratuitement).
**Connu alors** : annule la question en attente du même jour.

## 2026-10-11 · LES DEUX · Comparateur de soirée algo / historique

`scripts/run_reference_slate.py <date>` lit la liste pré-match
(`slate_prediction`, choix de l'auteur : pas de fichier ressaisi), compare
P(DD | joue) au DD% historique pondéré par N(minutes prévues, σ de l'algo)
(saison et N−1, poids 0,5 ; historique tronqué à la veille). Signal si
|écart| > 2 se et n effectif ≥ 15, avec se = √(P_algo(1 − P_algo)/n_eff) : la
fluctuation de l'historique si l'algo a raison — l'erreur-type de la
référence vaudrait 0 sur un historique sans DD et signalerait tout (vu sur la
liste WNBA du 16/08). Alerte quand un membre de la rotation est déclaré
absent (rôle possiblement modifié). Diagnostic seulement (ligne du même jour).
**Connu alors** : approximation normale grossière à P très faible ; sur la
liste WNBA du 16/08, 2 signaux sur 16 (Cloud : 0 DD sur ~52 matchs effectifs
pour 9,7 % annoncés ; Johnson : 8 % observés pour 1,2 %), à lire comme pistes
d'audit.

## 2026-10-12 · NBA · Présaison : lecture personnelle, hors modèle

Demande de l'auteur, pour connaître les joueurs : la présaison de la saison en
cours est ingérée dans `reference.duckdb` seulement, `season_type = 'PRE'`
(`run_reference_fetch.py --presaison`), et exportée en CSV
(`run_reference_export.py`). Jamais dans `ddvalue.duckdb`, jamais dans le
modèle ni dans le comparateur : les trois lecteurs de la base de référence
filtrent `'RS'` (pré-enregistrement §1, minutes de présaison non
représentatives). Aucune carte Winamax de présaison : le test de
`CITY_TO_ABBR` NBA attend la première carte de saison régulière.
**Connu alors** : 2026-27 au 11/10, 36 matchs, 536 joueurs ; somme des
points joueurs = score équipe sur les 72 lignes.

## 2026-10-13 · NBA · Page joueurs HTML, même statut que l'export CSV

Demande de l'auteur, format plus visuel : `run_reference_html.py` écrit
`reports/<ligue>/joueurs.html` (autonome, gitignorée). Une ligne par joueur
et par période (`analysis.reference.tableau_joueurs`, présaison en bloc
séparé, testé), fiche par joueur, matchs détaillés pour la saison régulière
précédente et la saison en cours. La saison en cours vient de la base de
production en lecture seule (alimentée par la tâche Matin), comme dans
`run_reference_slate.py`. Mise à jour par `scripts/maj_joueurs.bat`, à la
main : aucune tâche planifiée ajoutée. Lecture personnelle, hors modèle
(ligne du 12/10).
**Connu alors** : 6 519 lignes joueur-période, 1,6 Mo, présaison au 12/10.

## 2026-10-17 · NBA · Page joueurs : tâche planifiée DDValue-Joueurs

Demande de l'auteur : régénération chaque matin. Tâche `DDValue-Joueurs`,
quotidienne à 09:15 (`scripts/task_joueurs.bat`, log `logs/joueurs.log`) :
entre deux passages de Matin (:00 et :30), pour ne jamais lire la base de
production pendant une écriture. Rattrapage au réveil (StartWhenAvailable),
pas de réveil du PC (`WakeToRun` faux) : une page de lecture ne le justifie
pas. Un échec de la collecte de présaison n'empêche pas la page. Remplace le
« aucune tâche planifiée ajoutée » de la ligne du 13/10.
**Connu alors** : premier passage manuel le 17/10 à 14:04, effet vérifié
(log, page réécrite, présaison 67 matchs jusqu'au 16/10).

## 2026-10-17 · NBA · Onglet « À suivre » : potentiel et minutes, pas la forme

Demande de l'auteur : repérer des outsiders capables d'un DD quand ils ont du
temps de jeu, pour une analyse manuelle à côté de l'algo. Sa première idée,
trier sur la forme des 5-10 derniers matchs, est écartée : M1 (04/10) a
mesuré ce signal comme du bruit en NBA (+4,8 pt de surestimation). Choix
de l'auteur : ma version (`reference.reperage`, testée) :
- potentiel, sur la saison régulière en cours et les deux précédentes : DD%
  des matchs à >= 28 min, et P(DD) à 30 min par les taux par minute
  (`reference.p_dd_taux`, Poisson, catégories indépendantes, DD officiel) ;
- opportunité : minutes des 5 ou 10 derniers matchs contre la moyenne du
  reste de la période, présaison incluse ou non ;
- contexte récent affiché, jamais triable ;
- en saison, rotation déclarée absente le jour même (`absents_rotation`,
  rotation de M5) ;
- liste personnelle `data/<ligue>/a_suivre.txt`, toujours affichée.
Seuils de minutes dans les profils (NBA 28/30 ; WNBA 23/25, ×40/48, non
mesuré), le reste dans `config.py` (`REPERAGE_*`).
**Mesure** (`scripts/run_reperage_eval.py`, `reports/nba/reperage_eval_report.txt`) :
1 915 joueur-saisons 2015-16 à 2025-26, 36 199 matchs à >= 28 min prédits
depuis les seuls matchs à 8-22 min de la même saison. Taux par minute :
biais −2,3 pt [−2,7 ; −1,8], quintile haut 40,3 % prédit pour 41,7 % observé.
Surdispersion binomiale négative : −2,8 pt, écartée. Logit en minutes : calculable sur 2 %
des cas seulement, biais +22,1 pt.
**Connu alors** : `reference._logit_dd`, linéaire en minutes, est mal
spécifié même dans la plage observée (test synthétique Poisson : −5,8 à
+4,8 pt selon le point, contre ±2 pt en log-minutes). Il alimente la colonne
`dd_logit` de `run_reference_project.py` et `run_reference_slate.py`, affichée
seulement (le signal du comparateur repose sur `dd_distrib`). Non corrigé ici ;
le test existant ne le vérifiait qu'à 30 min, où l'erreur est faible par hasard.
Lecture personnelle, hors modèle ; un pari manuel s'enregistre avec
`log_bet.py --hors-regle --motif`.

## 2026-10-18 · NBA · « Ma liste » modifiable depuis la page

Demande de l'auteur : ajouter et retirer des joueurs depuis l'interface. Une page
locale ne peut pas écrire `data/<ligue>/a_suivre.txt` : le fichier reste la
base, les ajouts et retraits faits dans la page (étoile sur chaque ligne de
l'onglet, bouton dans la fiche) sont conservés dans le stockage du
navigateur (`ddvalue.liste.<ligue>`) et survivent aux régénérations.
« Exporter » produit un `a_suivre.txt` complet, un identifiant NBA par ligne
avec le nom en commentaire (un nom en sous-chaîne peut devenir ambigu, un
identifiant non). La page embarque désormais tous les joueurs de saison
régulière de la période ; le repérage filtre sur la nouvelle colonne `vu`
de `reference.reperage` (testée).
**Connu alors** : stockage propre à un navigateur et à un poste ; vidé avec
les données du navigateur. L'export est la sauvegarde.

## 2026-10-19 · LES DEUX · Paris hors règle exclus des comptes du protocole

Le §1 gèle les opérateurs (Winamax, Unibet, Betclic) et le §6 interdit d'en
ajouter : un opérateur hors §1 n'entre jamais dans le protocole
(`journal.BOOKS_HORS_PROTOCOLE`), accepté seulement avec `hors_regle` et un motif.
**Défaut corrigé au passage** (antérieur, aucun pari en base dans les deux
ligues, rien de faussé) : `etat_mesure` comptait les paris hors règle dans le
protocole — 200 paris papier, test d'arrêt, P&L, drawdown. Un pari hors
règle portait une `p_model`, rien ne l'écartait ; et un pari déclaré hors
règle qui passait les conditions du §2 n'était même pas marqué. Désormais
tout pari `hors_regle` porte `HORS PROTOCOLE` dans `notes` (y compris un pari
hors §1 qui passerait la règle), `etat_mesure` les exclut de tous les comptes
du protocole et donne leur bilan à part (`*_hors_protocole`, affiché par
`log_bet.py etat`). Testé (`test_journal_synthetic.py` §5 bis, §6).
**Connu alors** : un pari enregistré avant la liste pré-match l'est sans
`p_model` (données incomplètes).

## 2026-10-19 · NBA · Onglet « À suivre » : filtre équipes, fenêtres 1-10, cote seuil mesurée

Demande de l'auteur : filtre multi-équipes, fenêtres de 1, 2 et 3 matchs en plus
de 5 et 10, et une cote seuil de value par joueur, pour des analyses sans
l'algo. Lecture exploratoire, hors protocole.
**Mesure** (`scripts/run_reperage_seuil_eval.py`,
`reports/nba/reperage_seuil_eval_report.txt`) : P(DD | joue) calculée avec
ce que la page aurait vu la veille (`reference.historique_avant`, test de
fuite), 219 005 matchs de test 2017-18 à 2025-26, σ et recalibration
estimés sur les seules saisons antérieures. Critère fixé avant lancement :
|biais| <= 1 pt sur l'ensemble, les « minutes en hausse » (+5 min) et les
outsiders, puis perte log minimale.
- Forme pure (taux et minutes des N derniers) : la pire partout, +7,6 pt
  quand les minutes montent à N = 1, +2,3 pt à N = 5 — M1 retrouvé.
- Taux de la période, minutes ~ N(moyenne des N derniers, σ ≈ 6,7) (V2) :
  passe à N = 5 et 10, mais surestime de +1,3 à +1,8 pt entre P = 20 et 80 %,
  la zone des paris. Platt écartée (−2 à −5,6 pt au-dessus de 40 %).
- **Ajout après lecture des résultats, déclaré** : V2 + recalibration
  isotonique (`table_isotonique`, saisons antérieures). N = 5 : ensemble
  −0,20 pt, minutes en hausse +0,99, outsiders −0,24, zone 20-80 % −0,02 pt.
  N = 1 à 3 : +1,6 à +3,1 pt quand les minutes montent, aucune méthode ne
  passe.
- Sous-groupes (N = 5) : 1er match de la saison +0,9 pt [+0,2 ; +1,5] ;
  changement d'équipe dans la fenêtre +6,8 pt [+0,8 ; +12,3] entre 20 et
  80 %. Au-delà de 85 % brut : < 160 matchs par tranche, DD observé plat.
**Décision** : cote seuil = `cote_mini_prix_unique(P)`, P = V2 + isotonique
sur les 5 derniers matchs de saison régulière, quelle que soit la fenêtre
affichée (`leagues/nba.py` : REPERAGE_SEUIL_FENETRE 5, SIGMA 6,699, TABLE,
P_MAX 0,85 ; WNBA neutralisée). Pas de cote après un changement d'équipe
dans la fenêtre, ni au-delà de 85 % brut ; astérisque quand la fenêtre est
en partie sur la saison passée. Présaison : équipes NBA seulement (12
joueurs « LON » écartés de la page et de l'export).
**Connu alors** : ni les absences du soir, ni la cote adverse ; ce n'est pas
l'algo (pas de copule, pas de réallocation). Le premier soir, la fenêtre est
celle d'avril 2026 : minutes de fin de saison (repos des titulaires,
banc des équipes éliminées).

## 2026-10-20 · NBA · Cote seuil par fenêtre (V4), remplace la cote sur 5 matchs

Demande de l'auteur : la cote seuil doit suivre la fenêtre choisie (minutes et
stats récentes). Méthode V4 (`reference.ajuster_seuil`, `p_seuil_brute`,
testées sur poids connus) : minutes prévues = b0 + b1·fenêtre + b2·période,
taux = c1·fenêtre + c2·période par catégorie, coefficients par moindres
carrés sur les saisons antérieures, puis table isotonique. Même critère que
le 19/10, fixé avant lancement.
**Mesure** (`run_reperage_seuil_eval.py`, 219 005 matchs de test) : V4
passe pour N = 1, 2, 3, 5 et 10, perte log la plus faible partout. Minutes en
hausse : −0,36 (N = 1) à −0,28 pt (N = 10), contre +3,1 à +0,4 pour V2 +
isotonique. Poids de la fenêtre : minutes 0,48 (N = 1) à 0,81 (N = 10),
taux 0,06-0,10 (N = 1) à 0,35-0,49 (N = 10) — les stats récentes comptent
peu sur un match, davantage sur dix. Zone 20-80 % : +0,12 à +0,35 pt de N = 1
à 5, aucune tranche significative ; N = 10 : +0,78 pt, tranche 50-60 %
+3,1 pt [+0,8 ; +5,4]. Changement d'équipe dans la fenêtre : +6,1 à
+10,7 pt (significatif) → pas de cote, inchangé ; 1er match de la saison :
+2 à +4 pt, rarement significatif → astérisque.
**Défaut corrigé** : la table de production, ajustée sur un sous-échantillon
de 150 000 matchs, bougeait de 1 à 2 pt en moyenne entre 20 et 80 % d'un
tirage à l'autre ; désormais ajustée sur tous les matchs éligibles,
déterministe (`--params`, deux exécutions identiques).
**Décision** : `leagues/nba.py` REPERAGE_SEUIL = {N: minutes, sigma, taux,
table, p_max 0,85} pour N = 1, 2, 3, 5, 10, recopié de
`reports/nba/reperage_seuil_params.json` ; WNBA neutralisée. La ligne du
19/10 (cote toujours sur 5 matchs, V2 + isotonique) est remplacée.

## 2026-10-20 · NBA · Premier soir : deux défauts du chemin pré-match corrigés, onglet « Ce soir »

- **Lecteur de cartes** (`run_slate_pregame.py`, `JOUEUSE_RE`) : exigeait une
  virgule, une cote entière (« 15 » chez Winamax) était ignorée SANS message —
  13 lignes sur 35 le 20/10. Accepte désormais les entiers ; algo relancé sur
  la carte complète.
- **Gabarit** (`prep_slate_template.py`) : ScoreboardV2 renvoie chaque match
  en double en 2026-27 ; dédoublonné par GAME_ID.
- **Transferts** : `run_slate_pregame` prend l'équipe du dernier match de
  saison régulière ; un joueur dont l'ancienne et la nouvelle équipe jouent
  le même match (Drummond, PHI → NYK) serait accepté avec la mauvaise équipe.
  Pas de garde-fou automatique : refusé par l'auteur le 20/10 (contrôle à la
  main, carte par carte, lors des transferts) ; le
  20/10, les transferts de la carte ont été écartés par le contrôle existant.
- Page joueurs : onglet « Ce soir (algo) », lecture seule de la dernière
  `slate_prediction` et des cotes des opérateurs
  (`cotes/<ligue>/cotes_JJ-MM-AA_3books.csv`, non versionné) ; pari du
  protocole = segment gelé et cote Winamax ou Unibet >= cote mini ; un
  opérateur hors §1 est affiché hors protocole. Cote retenue sur la carte = meilleure des deux
  opérateurs du §1.
**Connu alors** : 3 paris du protocole le 20/10 (Tatum, Duren, Queta, tous
Winamax). Tâche Gabarit non exécutée à 12:00, PC en veille non réveillé
(veille 11:59, reprise 19:36) ; lancée à la main.

## 2026-10-23 · NBA · Audit Avdija : poids K du prior des taux, mesuré, production inchangée

Cas Avdija (P(DD) 53 % pour ~25 % historique) : un match à 10 rebonds en 23
min pèse 42 % du taux de la saison, car K (poids du prior, en possessions) vaut
55 / 66 / 78 (pts / reb / ast), estimé par la dispersion ENTRE joueurs alors
que le prior est le passé du joueur lui-même. Candidat testé :
`player_rates._k_saison_a_saison` (variation d'un joueur d'une saison à
l'autre, réel NBA : 156 / 495 / 411), derrière `RATES_K_METHODE` (profil,
'inter' par défaut, WNBA neutralisée). Test synthétique à vérité connue
(`test_rates_k_synthetic.py`) : K retrouvé (703 pour 727), erreur sur le taux
divisée par 7 après 1 match.
**Mesure** (`scripts/run_k_backtest.py`, `reports/nba/k_backtest_report.txt`,
critère fixé avant lancement) : 9 saisons 2017-18 à 2025-26, 15 premiers matchs
d'équipe, segment gelé, n = 4 050.
- E1 : K actuel biais +1,42 pt [−0,04 ; +2,91], p calibration 0,055 ; candidat
  +3,02 pt [+1,64 ; +4,45], p < 0,001, perte log 0,5251 contre 0,5315.
- E2 (P_actuel − P_candidat >= 2 pt, n = 712) : actuel **+9,00 pt [+5,22 ;
  +12,93]**, candidat +3,37 pt [−0,59 ; +7,42].
**Décision : production inchangée** (critère (ii) non rempli : le candidat est
plus mal calibré sur l'ensemble). Le diagnostic est confirmé là où le K actuel
diverge — il y gonfle de 9 pt —, mais le candidat échange ce défaut contre un
biais général : les joueurs changent vraiment de rôle d'une saison à l'autre,
un K trop grand les fait apprendre trop lentement. Le bon K est entre les deux
; aucun balayage (règles d'ingénierie du projet, document privé), pas de valeur intermédiaire testée sans
décision de l'auteur.
**Connu alors** : les P de début de saison sont fragiles, surtout après un
gros premier match. Soirée du 23/10 : Towns (1,39 W, cote mini 1,33 au K
actuel, 1,44 au K candidat) perd sa value au K candidat, Edey (2,50, mini 2,09)
et Sarr (5,20, mini 4,61) la gardent.

## 2026-10-24 · NBA · Bilan du paper trading pré-enregistré, en unités ; premières lectures

Paper trading pré-enregistré : un bilan en unités et en ROI mis à jour chaque
soirée, et une analyse de ce qui marche, sans influencer l'algo (règles
gelées). `analysis/bilan.py` (testé, `test_bilan_synthetic.py`) reconstitue
les paris papier que le protocole déclenche :
segment gelé et meilleure cote Winamax / Unibet >= cote mini, mise fixe d'1 u,
dernière liste de chaque soirée + `cotes/<ligue>/cotes_JJ-MM-AA_3books.csv`.
Joueur absent = remboursé (Winamax confirmé, Unibet supposé). C'est le bilan
de la règle, en unités : aucun pari réel, aucun résultat financier.
`scripts/run_analyse_protocole.py` -> `reports/nba/bilan_analyse.txt` (gitignoré) ;
onglet « Bilan » de la page.
**Mise** : colonne de Kelly 1/8 plafonné à 2 u (P − 2 pt, donc positive si et
seulement si le pari se déclenche) fournie à titre HYPOTHÉTIQUE seulement.
**Contradiction signalée, non tranchée** : le §6 interdit de miser un montant
non standard pendant la mesure, et la P du segment est surestimée (cf.
ci-dessous) : un Kelly surmiserait. Aucune recommandation de mise variable.
**Constat au 23/10 (4 soirées, n petits — description, pas conclusion)** :
- 13 paris papier, 3 DD pour 5,3 attendus (écart-type 1,6), +5,23 u ; un seul gain
  (Queen, cote 15, +14 u) fait 268 % du P&L. Winamax seul : 8 paris, −4,77 u ;
  hors cotes >= 15 : 11 paris, −7,77 u.
- Value HORS segment (information) : 47 cas, 2 DD pour 10,2 attendus, −84 %.
  Cohérent avec le périmètre gelé (modèle non validé hors `big` 20-34).
- Calibration, tous joueurs ayant joué (n = 296) : P moy 16,4 %, DD obs 13,2 %,
  biais +3,3 pt [−0,5 ; +6,7], ECE 9,27 (réf. nulle 4,15, p < 0,001). Segment :
  P 36,9 % pour 25,5 % observés (n = 47, +11,3 pt, p = 0,035). Tranche P >= 40 %
  (n = 35) : P 56,8 %, historique 2024-26 des mêmes joueurs 51,9 %, observé
  31,4 % : 11 DD pour ~18-20 attendus, soit le modèle ET l'historique en défaut
  sur ces quatre nuits. Hypothèse (non testée) : début de saison.
- Minutes : erreur moyenne −0,6 min, MAE 4,8 min : pas le problème. Mais le DD
  suit l'écart de minutes (segment : −3 min -> 10,5 % observé pour 30 % prévu ;
  +3 min -> 63,6 % pour 52 %).
- Marché contre modèle (n = 296, 1/cote brut, marge incluse) : perte log
  0,3355 contre 0,3657 pour le modèle. Quand P dépasse l'implicite de 3 pt ou
  plus, le DD réalisé (6-17 %) est sous les deux.
- Prix : Winamax plus haut que Unibet 62 % du temps (33 % l'inverse). Les cotes
  >= 14 (n = 164) donnent 1,8 % de DD pour 5,6 % implicites : les prix « par
  défaut » (Unibet 15, Winamax 30) ne sont pas des cadeaux.
**Connu alors** : aucun joueur n'a encore 2 matchs 2026-27 dans l'échantillon
(effet de début de saison non séparable) ; la comparaison marché utilise des
cotes saisies à la main, une erreur de transcription reste possible.

---

## 2026-10-24 · NBA · Contrôle des lignes de cotes lues

**Faits (mesurés du 20 au 24/10).** Les cotes saisies n'entrent pas toutes
dans l'algo. Lignes écartées : transferts (joueur dont le dernier match réel est
d'une autre équipe que le match listé : 5 le 20/10, 27 le 21/10, 3 le 22/10 ;
écartés par conception, refus de l'auteur de tout garde-fou automatique), recrues
inconnues de la base (6 le 21/10), 1 faute de ma part. Cause de la faute : une
carte fabriquée avec `.replace(".", ",")` sur la ligne entière, qui a transformé
« P.J. Washington » en « P,J, Washington » (non résolu, absent du slate du 24/10).
Avant le 20/10, `parse_odds_file` ignorait en silence toute ligne non reconnue
(cotes entières : 13 lignes sur 35).
**Décision.**
- `bilan.carte_depuis_csv` fabrique la carte (seul le point décimal du prix devient
  virgule, testé sur noms à point et cotes entières) ; plus de `.replace` à la main.
- `run_slate_pregame.py` imprime à chaque lancement un CONTRÔLE DES LIGNES : lignes
  du fichier / lues / retenues, écartées par cause (illisibles, équipe non résolue,
  joueuse inconnue, équipe incohérente), et liste les lignes illisibles. Information
  seulement, aucun effet sur le calcul. Le slate du 24/10 est relancé : 81 sur 81.
- Liste du matin : on ne remplace PAS la liste d'une date à chaque relance (une carte
  partielle effacerait d'autres matchs). `slate_prediction` reste un upsert par
  (date, joueur) ; les lignes du matin de joueurs absents de la carte du soir
  subsistent. Impact limité au suivi de calibration, jamais au bilan (qui exige une
  cote Winamax / Unibet). Recommandation : saisir toute la nuit à chaque relevé.
- Opérateur hors §1 : PAS dans le protocole (§6 interdit d'ajouter un opérateur
  pendant la mesure). Vue élargie HORS PROTOCOLE :
  `paris_protocole(..., books=COLONNES_COTES)`, jamais mêlée au bilan de la mesure
  ni à `is_value`.

---

## 2026-10-26 · NBA · Mode aperçu de la liste pré-match (avant les cotes)

Demande de l'auteur : voir les cotes mini de la soirée avant d'avoir les cotes.
`run_slate_pregame.py --apercu` lit le gabarit de `prep_slate_template.py` tel
quel (lignes « Nom - » sans cote) ; `cote_carte` reste NULL, `is_value` faux.
Aucun effet sur P(DD) (le modèle ne voit jamais les cotes). Les lignes sont
écrites dans `slate_prediction` pour alimenter la page ; la relance avec les
vraies cotes les écrase (même clé date, joueur). Les candidats du gabarit absents
de la carte finale subsistent sans cote : ils n'entrent pas dans le bilan (qui
exige une cote Winamax / Unibet) mais entrent dans la calibration cumulée, qui
est informative. Hors apercu, une ligne sans cote reste signalée « non lue ».

---

## 2026-10-28 · NBA · Betclic rejoint les cotes prenables

Demande de l'auteur : une colonne Betclic. Betclic est un des trois opérateurs du §1 du
pré-enregistrement (Winamax, Unibet, Betclic) : il ENTRE dans le protocole, sans
amendement (contrairement à un opérateur hors §1). `analysis.bilan` :
`BOOKS_PROTOCOLE = (winamax, unibet, betclic)`, `COLONNES_COTES` ajoute `betclic` ;
les CSV de cotes d'avant le 28/10 n'ont pas la colonne (lue comme vide, aucun pari
passé ne change). Le pari reste : segment gelé ET meilleure cote des trois opérateurs
>= cote mini, au meilleur prix. Page : colonne Betclic dans « Ce soir ».
**Réserves non vérifiées** : remboursement du non-partant chez Betclic (confirmé pour
Winamax seulement, hypothèse pour Unibet) ; définition du double-double Betclic
(« Joueur - Double Double ») supposée identique. Betclic ne cote pas tous les joueurs
(liste plus courte que Winamax / Unibet, certaines captures coupées).
**Effet sur la mesure** : les paris du 28/10 viennent de la meilleure cote des trois ;
comme le §1 prévoyait déjà les trois opérateurs, aucune rupture de protocole. À
surveiller : Betclic raccourcit parfois les cotes (prix inférieurs) mais pas toujours.

---

## 2026-11-03 · NBA · Mises à jour automatiques arrêtées, tout est manuel à la demande

Plus de lancements automatiques par le Planificateur de tâches : les mises à
jour se font à la main, à la demande. Désactivées (pas supprimées,
réactivables avec `Enable-ScheduledTask`) : `DDValue-Matin` (ingestion, rapports
d'absence du matin), `DDValue-Absence`, `DDValue-Gabarit` (gabarit du soir),
`DDValue-Joueurs` (page de référence, 09:15). `DDValue-Sauvegarde` (copie locale de la
base, 11:00, hors dépôt public) reste active : ce n'est pas une mise à jour. Les
rapports d'absence de journée se récupèrent à la main (URL horodatées toutes les
15 min depuis le 29/10), et restent téléchargeables après coup : aucune donnée
n'est perdue par l'arrêt de la collecte automatique.

---

## 2026-11-22 · NBA · Exception ponctuelle : statuts d'absence TTFL injectés à la main

Choix de l'auteur (soirée du 22/11) : injecter les statuts d'un récapitulatif TTFL,
plus récent que le dernier rapport officiel publié (13:15 ET), via
`run_ingest_availability.py --manuel data/nba/absences_manuel_22-11-26_ttfl.csv`
(source `manuel`, 61 lignes, 56 appariées). Écart à la source officielle, limité à
cette soirée ; pas une nouvelle règle.
**Effet mesuré** : aucun pari ne change (0 avant, 0 après) ; P(DD | joue) du
segment bouge d'au plus +1,3 pt (Hartenstein), minutes prévues d'au plus +0,4.
Raison : le statut d'un joueur ne change que SA P(joue) ; la réallocation des
minutes vers les coéquipiers n'est branchée dans aucun chemin de prédiction
(ligne en attente « M5 », toujours ouverte). Une absence majeure (SGA, Towns)
ne fait donc presque pas monter les minutes des coéquipiers dans l'algo.
→ *Raison fausse, annulée le 2026-11-29 (la réallocation est branchée dans le
chemin pré-match depuis le 04/10), voir plus bas.*
**Piège** : `load_manual` horodate `captured_at` à l'heure de saisie, alors que
les rapports officiels sont horodatés en heure ET. Un rapport officiel plus
tardif de la même soirée serait classé AVANT la saisie manuelle et ignoré pour
les joueurs saisis : supprimer les lignes `source = 'manuel'` du 22/11 avant
toute relance sur un rapport officiel ultérieur.

---

## 2026-11-29 · NBA · Réallocation pré-match : branchée depuis le 04/10, docs corrigés

Constat sur le code : `PREGAME_REALLOCATION = True` (`leagues/nba.py`, adopté le
04/10/2026, M5 étape 2) est appliqué dans `pipeline.predict_pregame_slate`, le
chemin de `run_slate_pregame.py`, dès qu'un rapport d'absence est fourni ; couvert
par `test_pregame_synthetic.py`. Absent de `pipeline.predict_slate` (rétrospectif,
`run_slate.py`). Neutralisé en WNBA (`False`). Annule la raison donnée le 22/11
(« branchée dans aucun chemin de prédiction ») et la ligne « M5 » des décisions en
attente, retirée ; `ETAT_NBA.md` §1 corrigé dans le même sens.
**Conséquence non résolue** : l'effet faible du 22/11 (minutes prévues +0,4 au
plus) n'a pas la cause qui y était écrite. Non ré-expliqué, aucune mesure faite ;
pistes non testées : α = 0,156 ne transfère qu'une fraction de la vacance ; seuls
les absents OUT / DOUBTFUL en rotation comptent ; statuts peut-être déjà OUT dans
le rapport de 13:15 ET.
**Connu alors** : correction de documentation seule, aucun changement de code ni
de paramètre.

---

## Décisions en attente d'arbitrage

| Sujet | Origine | Échéance |
|---|---|---|
| M5 bis : réallocation SYMÉTRIQUE (vacance de référence déclarée), à mesurer hors échantillon | M5 étape 2, 04/10 | avec M4, après 3-4 semaines de 2026-27 |
