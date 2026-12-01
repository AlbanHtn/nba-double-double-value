# ÉTAT — WNBA

> Source de vérité de l'état courant. **Plafond : 150 lignes.** Ce qui est
> résolu part dans `JOURNAL.md`, ce qui est arbitré part dans `DECISIONS.md`.
> Si ce fichier dépasse 150 lignes, c'est qu'il contient de l'historique.
>
> Issu de `01_ETAT_ET_THESE.md` (29/09/2026). Les §4 et §7 à §12 d'origine
> sont dans `JOURNAL.md`, tels quels ; la numérotation des sections restantes
> est conservée pour ne pas casser les renvois « §3 » du code.
>
> Dernière mise à jour : 29/09/2026

---


## 1. Où en est le projet

`run_ingest.py` lancé le 05/08/2026 : 3 saisons WNBA (2024, 2025, 2026 en
cours) en base, 14 379 lignes joueur-match. `run_all_checks.py` : 13/13
suites passent (12 héritées + `test_pregame_synthetic.py`, 06/08/2026).
L'Expérience 0 (kill-switch) a tourné sur ce réel — voir §3. Collecte du
rapport d'absence démarrée le 05/08/2026 (`run_ingest_availability.py`,
39 lignes, 100 % appariées). Première liste pré-match produite le 06/08/2026
(`run_slate_pregame.py`) — voir §7 pour le détail de ce nouveau module.
Reste jamais lancé : `run_exp0_followup.py`, `run_exp0_big_refit.py`.

## 2. Thèse d'edge

**Non confirmée à ce stade — Expérience 0 en verdict KILL (§3).** La thèse
structurelle NBA (dépendance pts/reb/ast qui survit au conditionnement sur
les minutes) ne se transpose pas telle quelle sur cette première mesure
WNBA. Pas de thèse d'edge à écrire pour l'instant ; ne pas en construire une
sur cette seule mesure (fenêtre courte, une saison partielle + deux saisons
antérieures, aucune validation temporelle stricte train/test encore posée
pour cette question précise).

## 3. Ce que la mesure a falsifié

**Expérience 0, données réelles (05/08/2026, 14 379 lignes, 465
joueuse-saisons) : KILL.**

- Delta inconditionnel (dépendance brute) : +5,37 pt.
- Delta conditionnel aux minutes (M1, population pertinente) : **+1,01 pt**,
  sous le seuil kill-switch `config.KILL_SWITCH_DELTA_PP = 1,5 pt`.
- 81,3 % du delta brut est expliqué par les minutes seules.
- Rapport de preuve : `reports/wnba/exp0_report.txt` /
  `reports/wnba/exp0_verdict.json` (versionnés, état du 05-06/08/2026).

**Réserve non résolue, à garder à l'esprit avant de traiter ce KILL comme
définitif** : la marginale `pts` conditionnelle (`pc_pts`) reste mal
calibrée en agrégat même après le correctif §4 — `calibration_test` donne
ECE 1,55 pt vs référence sous hypothèse nulle 0,74 ± 0,18 pt, p = 0,000.
Diagnostic poussé : le biais n'est pas au niveau du taux de base par
joueuse-saison (corrigé, §4) ni un artefact de bornage à `target∈{0,1}`
dans `recalibrate()` (vérifié : prédiction moyenne exactement 0,0000/1,0000
sur ces joueuse-saisons). Il est concentré sur `min_dev` très négatif (jouer
nettement moins que d'habitude) : sur-prédiction constante en signe sur
~10 bins consécutifs entre `min_dev` -16 et -1.

Hypothèse "spline trop rigide" **testée le 06/08/2026 et écartée** : refit
avec nœuds étendus (`±12`, puis nœuds asymétriques jusqu'à -16) — ECE bande
0-12 min quasi inchangée (2,35 → 2,33 pt), delta conditionnel stable
(+1,00 à +1,07 pt selon le jeu de nœuds, toujours sous le seuil 1,5 pt).
Plus de courbure ne corrige quasiment rien : ce n'est pas un problème de
placement de nœuds.

Nouvelle hypothèse, plus probable et plus coûteuse à corriger, **non
testée** : `fit_minutes_effect` pool UNE SEULE pente d'effet-minutes sur
toute la ligue. `recalibrate()` ne force que la MOYENNE par joueuse-saison à
retomber juste, pas la FORME — si la sensibilité réelle du scoring à une
perte de minutes varie par joueuse (titulaire sortie en garbage time vs
remplaçante à qui il manque du temps de jeu), une pente unique partagée ne
peut pas le capturer, quel que soit le nombre de nœuds. Correction
nécessiterait un effet minutes à pente variable par joueuse (modèle
hiérarchique) — changement de modèle, pas de réglage. **Non prioritaire** :
le delta conditionnel reste stable (~1,0-1,07 pt, sous le seuil) sur tous
les jeux de nœuds testés, donc cette réserve ne remet pas en cause le KILL
lui-même. **Le KILL tient avec cette réserve acceptée, pas résolue** — à
recreuser seulement si le fil pts redevient prioritaire (ex : joueuses à
faible usage proches du seuil `P_MIN_AFFICHE` de `run_slate.py`, où un biais
de quelques pt peut faire basculer l'affichage).

## 5. Ce qu'il reste à faire

Mis à jour depuis `00_PORTAGE_DEPUIS_NBA.md` §7 :

1. ~~Trancher le problème des cotes à un seul prix~~ — fait, 06/08/2026
   (voir `DECISIONS.md`, 2026-08-06).
2. ~~`run_ingest.py`~~ — fait, 05/08/2026, 14 379 lignes.
3. ~~Démarrer la collecte du rapport d'absence WNBA~~ — fait, 05/08/2026,
   `run_ingest_availability.py` 2026-08-05, 39 lignes, 100 % appariées.
   Créneaux tardifs (17h/18h30/20h30 ET) pas encore capturés ce premier soir
   — à relancer plus tard dans la soirée quand ils sont publiés (heure de
   l'Est, 6h derrière la France en août — piège identifié le 06/08/2026 en
   croyant les avoir "dépassés").
4. ~~`run_exp0.py`~~ — fait, verdict KILL (§3), avec réserve pts non résolue.
5. ~~Revoir `journal.py`~~ — périmètre sorti dans les profils le 01/10/2026
   (migration, étape 5). La WNBA garde le périmètre NBA (`big`, 20-34 min,
   DD Oui) faute de pré-enregistrement propre, cf. `leagues/wnba.py`.
6. ~~Investiguer la spline minutes (`MINUTES_KNOTS`)~~ — testé 06/08/2026,
   écarté (§3). Piste restante si on reprend ce fil : pente d'effet-minutes
   variable par joueuse (modèle hiérarchique), non prioritaire.
7. ~~Liste pré-match sans box score~~ — fait, 06/08/2026, voir §7.
8. Pré-enregistrement WNBA : toujours prématuré, aucun changement depuis le
   portage.
9. Bandes de minutes du rapport Exp0 (`0-12` … `34+`) codées en dur dans
   `analysis/exp0_dependence.py` (règle 7), calibrées pour un match NBA de
   48 min : la bande `0-12` est vide en WNBA. Laissé tel quel pendant la
   migration (refactor pur), à passer dans les profils ensuite (29/09/2026).

## 6. Chiffres à ne pas re-dériver

- Ingestion 05/08/2026 : 14 379 lignes joueur-match, 3 saisons (2024 : 4 515 ;
  2025 : 5 407 ; 2026 en cours : 4 457).
- Expérience 0, 05-06/08/2026, 465 joueuse-saisons : delta inconditionnel
  +5,37 pt, delta conditionnel minutes +1,01 pt, part expliquée par minutes
  81,3 %, seuil kill-switch 1,5 pt → **KILL**.
- Expérience 0 relancée le 29/09/2026 sur la base actuelle (14 822
  observations, 471 joueuse-saisons, matchs 2026 ingérés depuis) : delta
  inconditionnel +5,46 pt, conditionnel **+1,14 pt**, part minutes 79,1 % →
  toujours KILL, marge au seuil réduite (0,36 pt contre 0,49). Rapport
  versionné laissé à l'état du 06/08. Sortie d'`exp0` déterministe depuis
  le 01/10/2026 (tri explicite au chargement, DECISIONS.md).
- Calibration `pc_pts` (post-correctif §4) : ECE 1,55 pt vs référence nulle
  0,74 ± 0,18 pt (p = 0,000, n = 13 872). Réserve non résolue, cf. §3.
- Priors de shrinkage : depuis le 06/08/2026, groupés par bande d'usage
  (`config.SHRINKAGE_USAGE_BANDS = 5`), plus par archétype seul.
- Balayage demi-vie des taux (06/08/2026, saison test 2025) : ECE pts entre
  3,86 pt (demi-vie 8) et 4,00 pt (sans décroissance) selon la demi-vie,
  minimum proche à 15 matchs, retenu comme défaut (`RATES_HALF_LIFE_GAMES`).
  Écarts modestes, pas un gain spectaculaire — cf. §8.
