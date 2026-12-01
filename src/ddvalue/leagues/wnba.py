"""Profil WNBA. Constantes propres à la ligue, extraites de `config.py` le
29/09/2026 sans modification de valeur ni de commentaire.

Marquages (cf. docstring de `config.py`) : [STRUCTUREL] règle du jeu,
[HÉRITÉ] valeur MESURÉE sur la NBA et jamais vérifiée en WNBA, [ADAPTÉ]
valeur NBA rescalée à la main — un raisonnement, pas une mesure.
"""

LEAGUE_LABEL = "WNBA"   # préfixe des cartes de cotes

# --- Ligue -------------------------------------------------------------
# [ADAPTÉ] nba_api sert les deux ligues depuis le même client. '10' = WNBA,
# '00' = NBA (vérifié le 05/08/2026 : LeagueGameLog(league_id='10', ...)
# renvoie bien les box scores WNBA, mêmes colonnes que le NBA).
LEAGUE_ID = "10"

# [STRUCTUREL] Ville -> `team_abbr` tel que vu dans `team_game` (nba_api).
# Sert à rapprocher les en-têtes de match d'une carte de cotes (« New York
# Liberty - Seattle Storm ») au `team_id` interne, dans
# `run_slate_pregame.py`. Clé sur la VILLE plutôt que le nom d'équipe : les
# noms d'équipe sont plus sujets aux fautes de frappe/de mémoire que les
# villes (ex. carte du 05/08/2026 : « Atlanta Dram » pour Atlanta Dream).
# 13 franchises WNBA en 2026 (Golden State, Portland, Toronto : expansions
# récentes) — table fixe, pas une constante à calibrer.
CITY_TO_ABBR = {
    "atlanta": "ATL", "chicago": "CHI", "connecticut": "CON", "dallas": "DAL",
    "golden state": "GSV", "indiana": "IND", "los angeles": "LAS",
    "las vegas": "LVA", "minnesota": "MIN", "new york": "NYL",
    "portland": "PDX", "phoenix": "PHX", "seattle": "SEA", "toronto": "TOR",
    "washington": "WAS",
}

# --- Périmètre -------------------------------------------------------------
# [ADAPTÉ] Format de saison WNBA : année civile seule ("2025"), pas "2024-25"
# comme en NBA — vérifié via nba_api (saison 2025 : 16/05/2025 -> 11/09/2025,
# 5407 lignes joueur-match). 2026 est la saison EN COURS au moment du portage
# (débutée en mai, incomplète) : incluse pour l'ingestion et l'usage en
# production, mais PAS comme saison de test de backtest tant qu'elle n'est
# pas terminée (mi-septembre selon docs/PROTOCOLE_SAISON.md).
SEASONS = ["2024", "2025", "2026"]

# [STRUCTUREL] Calendrier : une saison WNBA tient dans l'année civile, libellée
# par l'année (« 2026-08-05 » -> « 2026 »). Cf. `config.saison_de`.
SEASON_START_MONTH = 1
SEASON_LABEL_TWO_YEARS = False

# --- Filtres d'échantillon -------------------------------------------------
# [ADAPTÉ, proposition] La NBA exige 20 matchs sur une saison de 82 (24 %).
# Une saison WNBA fait ~44 matchs : reproduire la même PROPORTION donnerait
# ~11 matchs, pas 20 (qui exclurait une part disproportionnée du roster).
# Valeur choisie par raisonnement, PAS mesurée — à valider dès qu'un backtest
# WNBA existe (le même risque de marginales instables sur trop peu de matchs
# s'applique, cf. commentaire NBA d'origine).
MIN_GAMES_PLAYER_SEASON = 11

# --- Archétypes (dérivés du profil per-36, pas d'appel API supplémentaire) --
# [NOUVEAU, mesuré 06/08/2026] Nombre de bandes d'usage (quantiles de
# minutes_mean) pour le prior de shrinkage bayésien de `shrink_marginals`
# (analysis/exp0_dependence.py). Grouper le prior par SEUL archétype laisse
# passer un biais de marginale pts monotone en minutes_mean (+3,5 pt aux
# faibles minutes, -2,4 pt aux fortes, croisement ~22 min) : archétype
# (profil per-36) et minutes_mean (volume) sont orthogonaux, un pivot qui
# joue 8 min et un pivot qui en joue 32 partagent le même archétype "big"
# mais pas le même niveau de base. Confirmé par calibration_test (p=0.000 sur
# le décile bas). 5 bandes choisi pour rester au-dessus d'un effectif minimal
# par bande avec ~465 joueuse-saisons WNBA (une saison) ; à revoir si le
# nombre de joueuse-saisons change nettement.
SHRINKAGE_USAGE_BANDS = 5

# --- Modèle M1 : effet des minutes ----------------------------------------
# [ADAPTÉ] Spline sur l'écart de minutes intra joueur-saison. Les noeuds NBA
# (+-8, +-4, 0) représentent des écarts plausibles sur un budget de ~48 min ;
# resserrés au prorata de 40/48 pour la WNBA. Raisonnement, pas mesure.
MINUTES_KNOTS = (-6.5, -3.5, 0.0, 3.5, 6.5)

# --- Module minutes : baseline de rotation ---------------------------------
# [HÉRITÉ, À RE-FIT] Demi-vie de pondération par récence, en NOMBRE DE
# MATCHS. Calibrée côté NBA sur une saison de 82 matchs. Une saison WNBA de
# ~44 matchs justifie probablement une demi-vie plus courte (le même horizon
# calendaire représente une part de saison très différente) — valeur
# rétrécie par raisonnement, PAS mesurée. À reprendre avec le script de
# backtest minutes dès qu'une saison WNBA complète est en base.
MINUTES_HALF_LIFE_GAMES = 8

# [ADAPTÉ] Bascule prior saison précédente / saison en cours. w = n/(n+K).
# Rétréci au même prorata que MINUTES_HALF_LIFE_GAMES.
MINUTES_PRIOR_WEIGHT_GAMES = 6.0

# --- Forme récente, horloge calendaire d'ÉQUIPE (`recency.py`) -------------
# [MESURÉ le 06/08/2026, une seule saison réelle — pas de validation croisée]
# Utilisé UNIQUEMENT par `predict_pregame_baseline`/`predict_pregame_sigma`
# (le chemin pré-match POUR LES MINUTES) — PAS par `walk_forward_baseline`
# (chemin post-hoc/backtest, laissé sur l'ancienne horloge "matchs joués"
# pour ne pas rouvrir les scripts de backtest déjà validés le même soir), ET
# PAS par `predict_pregame_rates` (cf. juste en dessous — testé, écarté).
#
# Demande initiale de l'auteur : deux paliers (5 et 10 matchs), demi-vies
# différentes, mélangées. Testé (`scripts/sweep_form_halflife.py`, saison
# 2025 réelle, RMSE sur les minutes) : le mélange à deux paliers fait
# systématiquement MOINS bien qu'un seul palier bien choisi (ex. 5/10 mélangé
# à 60/40 : RMSE 6,638 ; meilleur mono-palier : RMSE 6,494) — le palier long
# dilue le signal de récence plutôt que d'ajouter de l'information. Balayage
# fin sur le mono-palier : minimum autour de 1,5-2 matchs D'ÉQUIPE (RMSE
# 6,27 à `FORM_PRIOR_WEIGHT_GAMES` réduit à 3, contre 6,68 pour l'ancien
# mécanisme à demi-vie 8 sur matchs joués). Retenu : demi-vie courte SEULE
# (`FORM_SHORT_WEIGHT = 1.0` désactive le second palier par défaut) — le
# mécanisme à deux paliers reste codé et utilisable (`recency.kernel_weights`
# accepte toujours `half_life_long`/`w_short`) si une saison supplémentaire
# de données change la conclusion.
#
# Prudence : un seul balayage, une seule saison de test (2025) — le vrai
# minimum RMSE mesuré était encore plus bas en poussant `FORM_PRIOR_WEIGHT_
# GAMES` vers 0, mais ça revient à ne quasiment plus faire confiance au prior
# de saison précédente même en tout début de saison suivante, un risque de
# surapprentissage sur ce seul historique — valeur retenue délibérément moins
# agressive que l'optimum brut du balayage.
FORM_HALF_LIFE_SHORT = 2.0

FORM_HALF_LIFE_LONG = 10.0

FORM_SHORT_WEIGHT = 1.0

FORM_PRIOR_WEIGHT_GAMES = 3.0

# [NOUVEAU, raisonné, pas mesuré] Fenêtre (en matchs d'équipe) pour le taux
# de présence récente, et force de l'élargissement de `sigma_minutes` qui en
# découle : sigma_final = sigma_base * (1 + FORM_PRESENCE_SIGMA_BOOST *
# (1 - taux_présence)). Une joueuse présente à 100 % sur la fenêtre n'est pas
# touchée ; une joueuse présente à 50 % voit son incertitude majorée de
# FORM_PRESENCE_SIGMA_BOOST/2. Distinct du rapport d'absence du jour (qui dit
# « aujourd'hui ») : ce signal dit « ces temps-ci, imprévisible », même si le
# rapport du jour ne signale rien.
FORM_PRESENCE_WINDOW = 10

FORM_PRESENCE_SIGMA_BOOST = 0.6

# [REVENU le 08/08/2026, décision stratégique de l'auteur, PAS mesuré par RMSE]
# `predict_pregame_rates` est repassé sur l'horloge du calendrier d'équipe
# (`recency.py`), comme les minutes — annule la décision du 06/08/2026
# ("écarté pour les taux") ci-dessous conservée pour mémoire.
#
# Le 06/08/2026, un balayage RMSE MOYEN (`sweep_form_rates.py`) montrait que
# la demi-vie courte n'aide pas la prédiction du cas typique. Ça reste vrai,
# mais ce n'est plus la question posée : l'objectif n'est plus de mieux
# prédire en moyenne, c'est de repérer les cas RARES où une joueuse gagne du
# temps de jeu ET de la production récemment plus vite que ne l'intègrent
# des algorithmes de pricing DD jugés peu sophistiqués (par comparaison aux
# marchés foot/tennis). Un signal qui dégrade le RMSE moyen peut être
# exactement le bon signal pour repérer un décrochage — objectif différent,
# pas mesuré, assumé délibérément non validé par la métrique moyenne. La
# marginale `pts` reste par ailleurs mal calibrée aux extrêmes d'usage
# (`docs/ETAT_WNBA.md` §3) : ce signal peut aussi amplifier du bruit de
# marginale, pas seulement du vrai décrochage de forme — à garder en tête en
# le lisant, d'où l'affichage du taux de DD saison à côté (`prep_slate_
# template.py`) pour juger chaque cas plutôt que de suivre le chiffre seul.
#
# Demi-vie choisie pour que l'horizon effectif reste proche de "10 derniers
# matchs d'équipe" (poids à 10 matchs ≈ 0,5^(10/3.5) ≈ 15 % du poids du
# dernier match — décroissant mais pas négligeable), pas mesurée par
# balayage cette fois (le balayage RMSE mesurerait la mauvaise chose, cf.
# ci-dessus).
FORM_HALF_LIFE_RATES = 3.5

# [DÉCISION DU 06/08/2026, remplacée le 08/08/2026 -- conservé pour mémoire]

# --- Module minutes : dispersion -------------------------------------------
# [ADAPTÉ] Bandes de niveau pour le prior d'écart-type des minutes. Le 48
# NBA (durée max d'un match) devient 40. Bornes intermédiaires rescalées au
# prorata (40/48 ~ 0,833) — PAS remesurées : le commentaire NBA d'origine
# donnait des sigma mesurés (~8,2 min en bas de fourchette, ~5,4 en haut) qui
# n'ont aucune raison de valoir pareil ici tant que ce n'est pas vérifié.
MINUTES_SIGMA_LEVEL_BANDS = [0, 8, 12, 17, 21, 25, 29, 40]

# [HÉRITÉ, À RE-FIT] Mêmes constantes que ci-dessus, mêmes réserves.
MINUTES_SIGMA_PRIOR_GAMES = 12.0

MINUTES_SIGMA_HALF_LIFE_GAMES = 12

# --- Module minutes : élasticité de remplacement ---------------------------
# [ADAPTÉ] Saison d'entraînement vs saison de test du backtest minutes.
# Choix : les deux DERNIÈRES saisons TERMINÉES (2026 est en cours au moment
# du portage, écartée du couple fit/test tant qu'elle n'est pas finie —
# même discipline que côté NBA, jamais de fuite du futur vers le passé).
MINUTES_FIT_SEASON = "2024"

MINUTES_TEST_SEASON = "2025"

# --- Module minutes : réallocation après absence ----------------------------
# [ADAPTÉ] Plafond de minutes d'une joueuse sur un match. 39 plutôt que 40 :
# même logique que le 42/48 côté NBA (personne ne joue l'intégralité du
# match), mais les effectifs WNBA sont plus courts (11-12 joueuses) et les
# minutes des titulaires plus lourdes qu'en NBA — marge resserrée par
# prudence, pas mesurée.
REALLOC_MINUTES_MAX = 39.0

# --- Module rates ----------------------------------------------------------
# [NOUVEAU, à valider] Demi-vie de pondération par récence des compteurs
# (pts/reb/ast) ET des possessions dans `walk_forward_rates`/
# `predict_pregame_rates`, en NOMBRE DE MATCHS. Avant le 06/08/2026, la
# couche "cette saison" du taux était une somme cumulée à poids égal — aucun
# signal de forme récente sur l'efficacité, seulement sur les minutes
# (`MINUTES_HALF_LIFE_GAMES`). N'existe pas côté NBA (mécanisme nouveau, pas
# un paramètre à re-fitter).
#
# Valeur choisie par balayage RMSE + ECE-au-seuil sur `run_rates_report.py`
# (2025, seul historique dispo) : {4, 8, 15, 20, 30, 45, ~sans décroissance}
# comparés. 15 est proche du meilleur sur les trois catégories (pts RMSE
# 4,556 le plus bas ; pts ECE 3,90 pt proche du minimum 3,86 à demi-vie 8 ;
# reb et ast ECE au minimum à 15). Écarts modestes (ECE pts : 3,86-4,00 pt sur
# toute la plage testée) — un vrai signal, pas juste du bruit de sweep, mais
# pas un gain spectaculaire. PAS de validation croisée formelle : un seul
# balayage sur une seule saison de test. Plus long que
# `MINUTES_HALF_LIFE_GAMES = 8` : le taux par possession est plus bruyant
# match par match que la minute jouée, une fenêtre trop courte sur-réagirait
# à une série chaude/froide sans signal réel.
RATES_HALF_LIFE_GAMES = 15.0

# [ADAPTÉ] La NBA exige 20 matchs sur 82 (24 %) avant qu'un joueur-saison
# entre dans l'estimation du K. Même proportion sur une saison WNBA de ~44
# matchs -> ~11. Raisonnement, pas mesure (même logique que
# MIN_GAMES_PLAYER_SEASON plus haut, cohérence délibérée entre les deux).
RATES_MIN_GAMES_PRIOR = 11
# [NEUTRALISÉ] Candidat 'saison' mesuré en NBA seulement (23/10/2026).
RATES_K_METHODE = "inter"

# --- Disponibilité (rapport d'absence) -------------------------------------
# [RÉINITIALISÉ] Le rapport officiel WNBA existe et est confirmé au même
# format que le NBA (même PDF, mêmes statuts, vérifié le 05/08/2026 — cf.
# INJURY_REPORT_BASE_URL). Mais les valeurs ci-dessous ont été MESURÉES sur
# la NBA (calibrate_p_play, saison 2025-26 complète) : les reprendre telles
# quelles laisserait croire à une mesure WNBA qui n'existe pas. Réinitialisé
# aux a priori NBA D'AVANT calibration (documentés, pas mesurés) — à
# recalibrer avec `ingest.availability.calibrate_p_play` dès qu'assez de
# rapports WNBA seront appariés à des box scores. Le pipeline de collecte
# est déjà opérationnel, contrairement à la NBA à l'équivalent stade du
# projet : la collecte peut démarrer dès ce soir.
AVAILABILITY_P_PLAY = {
    "OUT": 0.02,
    "DOUBTFUL": 0.25,
    "QUESTIONABLE": 0.50,
    "PROBABLE": 0.80,
    "AVAILABLE": 0.98,
    "NOT_SUBMITTED": 0.95,
}

# --- Rapport d'absence officiel ---------------------------------------------
# [NOUVEAU] Vérifié le 05/08/2026 : même infrastructure que le rapport NBA,
# chemin `wnba_injury` au lieu de `injury`. Format PDF identique (mêmes
# tokens, mêmes statuts, même structure Game Date / Matchup / Team / Player
# Name / Current Status / Reason) — `ingest.availability.parse_report_text`
# fonctionne sans modification. Avant : cette URL était en dur dans
# `ingest/availability.py` ; déplacée ici pour respecter la règle du projet
# NBA ("tout paramètre qui change un résultat vit dans config.py").
INJURY_REPORT_BASE_URL = "https://ak-static.cms.nba.com/referee/wnba_injury/Injury-Report_"

# [STRUCTUREL] Fuseau des versions du rapport d'absence : `captured_at` est
# l'heure que la ligue donne à la version (heure de l'Est), cf.
# `run_ingest_availability.horodatage`. Le journal la compare à l'heure du pari.
INJURY_REPORT_TZ = "America/New_York"

# --- Gabarit de carte pré-match (`prep_slate_template.py`) -----------------
# [NOUVEAU, raisonné, 08/08/2026] Filtre large — l'idée n'est pas de deviner
# qui aura une cote Winamax, mais de fournir une liste de candidates plus
# courte que "tout le roster" à élaguer à la main. Taux de DD EMPIRIQUE sur
# la saison en cours (matchs réels, pas une probabilité du modèle) : calculer
# une P(DD) modèle demanderait déjà le roster/matchup du soir, exactement ce
# qu'on cherche à construire.
SLATE_TEMPLATE_DD_RATE_MIN = 0.02

SLATE_TEMPLATE_MIN_GAMES = 3

# --- Signal de décrochage (`run_slate_pregame.py`) --------------------------
# [NOUVEAU, raisonné, pas mesuré, 08/08/2026] Marque une ligne "DÉCROCHAGE"
# quand le P(DD) recalibré par la forme récente (`predict_pregame_rates`,
# horloge courte) dépasse nettement le taux de DD EMPIRIQUE de la saison
# (`player_rates.season_dd_rate`) pour une joueuse habituellement discrète —
# exactement le cas que l'auteur veut voir ressortir : une joueuse qui grappille
# du temps de jeu et de la production récemment, plus vite que ne
# l'intègrent des algorithmes de pricing DD jugés peu sophistiqués. Aucune
# validation par backtest pour l'instant (pas assez de nuits accumulées en
# historique) — à revoir une fois `slate_prediction` mieux fourni.
SLATE_SURGE_SEASON_MAX = 0.05      # "habituellement discrète" = sous ce taux

SLATE_SURGE_RATIO_MIN = 2.0        # P(DD) forme récente au moins X fois le taux saison

SLATE_SURGE_MIN_AFFICHE = 0.03     # jamais masqué par la fenêtre d'affichage sous ce P(DD)

# --- Périmètre gelé du journal des paris (`journal.py`) ---------------------
# [HÉRITÉ NBA, aucun pré-enregistrement WNBA] Valeurs du pré-enregistrement
# NBA (§1), appliquées telles quelles en WNBA depuis le portage du 05/08/2026
# — `journal.py` les avait en dur pour les deux ligues. Conservées à
# l'identique (migration = refactor pur) ; un périmètre WNBA propre exigerait
# d'abord un pré-enregistrement WNBA, jugé prématuré (ETAT_WNBA §5).
SEGMENT_ARCHETYPE = "big"
SEGMENT_MIN_MINUTES = 20.0
SEGMENT_MAX_MINUTES = 34.0

# --- Réallocation dans le chemin pré-match (audit M5, étape 2) --------------
# [NON MESURÉ WNBA] Interrupteur coupé. Paramètres = replis neutres de
# config.REALLOC_*_DEFAUT, inertes tant que l'interrupteur est à False.
PREGAME_REALLOCATION = False
PREGAME_REALLOC_ALPHA = 0.5
PREGAME_REALLOC_BETA = 1.0
PREGAME_REALLOC_MODE = "marge"

# --- Base de référence historique (`analysis/reference.py`) ------------------
# [DIAGNOSTIC] Saisons de la base séparée `reference.duckdb` (DECISIONS
# 2026-10-11) : n'entrent jamais dans le modèle.
REFERENCE_SEASONS = [str(a) for a in range(2020, 2027)]
# [DIAGNOSTIC, non mesuré] Valeurs NBA ramenées à 40 min (× 40/48, arrondi).
REPERAGE_MINUTES_HAUTES = 23.0
REPERAGE_MINUTES_POTENTIEL = 25.0
# [NEUTRALISÉ] Cote seuil de l'onglet : mesurée en NBA seulement (19-20/10).
REPERAGE_SEUIL = None
