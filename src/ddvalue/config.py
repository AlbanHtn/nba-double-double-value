"""Configuration centrale. Tout paramètre qui change un résultat vit ici.

PORTAGE DEPUIS DxD_algo (NBA), 05/08/2026. Trois catégories de constantes
ci-dessous, marquées explicitement à chaque bloc :

  [STRUCTUREL]  dérive d'une règle du jeu ou d'une identité mathématique
                (durée du match, règle des lancers francs, seuil du DD...).
                Valide tel quel pour la WNBA, aucune mesure requise.
  [HÉRITÉ]      une valeur MESURÉE sur des données NBA (bootstrap, backtest,
                calibration). Sert de point de départ raisonnable, mais N'A
                PAS été vérifiée sur données WNBA. Attendu qu'un certain
                nombre de ces valeurs soient fausses pour cette ligue — c'est
                le sens même du portage. Ne pas les citer comme mesurées.
  [ADAPTÉ]      une valeur STRUCTURELLE de la NBA (ex: le 48 dans les bandes
                de sigma) rescalée à la main pour un match de 40 minutes.
                C'est un raisonnement, pas une mesure — à vérifier dès que
                les scripts de calibration auront tourné sur du réel WNBA.

Voir docs/archive/PORTAGE_WNBA.md pour le détail de chaque décision.

Depuis la fusion (29/09/2026), ce fichier ne garde que ce qui est commun aux
deux ligues ; les constantes propres à une ligue sont dans `leagues/`, avec
leurs marquages d'origine.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "sql" / "schema.sql"

# --- Profil de ligue -------------------------------------------------------
# Une seule variable décide de la ligue : DDVALUE_LEAGUE (`nba` par défaut).
# Les constantes propres à une ligue (règle du jeu, valeur calibrée sur cette
# ligue, périmètre gelé) vivent dans `leagues/<ligue>.py` ; les seuils
# méthodologiques restent ici. Tableau de partage : règles d'ingénierie du projet (document privé), règle 7.
# Résolution explicite, nom par nom : une constante absente d'un profil doit
# faire échouer l'import, pas tomber silencieusement sur une valeur par défaut.
LEAGUE = os.environ.get("DDVALUE_LEAGUE", "nba")
_profil = importlib.import_module(f".leagues.{LEAGUE}", __package__)

LEAGUE_LABEL = _profil.LEAGUE_LABEL
LEAGUE_ID = _profil.LEAGUE_ID
CITY_TO_ABBR = _profil.CITY_TO_ABBR
SEASONS = _profil.SEASONS
SEASON_START_MONTH = _profil.SEASON_START_MONTH
SEASON_LABEL_TWO_YEARS = _profil.SEASON_LABEL_TWO_YEARS
MIN_GAMES_PLAYER_SEASON = _profil.MIN_GAMES_PLAYER_SEASON
SHRINKAGE_USAGE_BANDS = _profil.SHRINKAGE_USAGE_BANDS
MINUTES_KNOTS = _profil.MINUTES_KNOTS
MINUTES_HALF_LIFE_GAMES = _profil.MINUTES_HALF_LIFE_GAMES
MINUTES_PRIOR_WEIGHT_GAMES = _profil.MINUTES_PRIOR_WEIGHT_GAMES
FORM_HALF_LIFE_SHORT = _profil.FORM_HALF_LIFE_SHORT
FORM_HALF_LIFE_LONG = _profil.FORM_HALF_LIFE_LONG
FORM_SHORT_WEIGHT = _profil.FORM_SHORT_WEIGHT
FORM_PRIOR_WEIGHT_GAMES = _profil.FORM_PRIOR_WEIGHT_GAMES
FORM_PRESENCE_WINDOW = _profil.FORM_PRESENCE_WINDOW
FORM_PRESENCE_SIGMA_BOOST = _profil.FORM_PRESENCE_SIGMA_BOOST
FORM_HALF_LIFE_RATES = _profil.FORM_HALF_LIFE_RATES
MINUTES_SIGMA_LEVEL_BANDS = _profil.MINUTES_SIGMA_LEVEL_BANDS
MINUTES_SIGMA_PRIOR_GAMES = _profil.MINUTES_SIGMA_PRIOR_GAMES
MINUTES_SIGMA_HALF_LIFE_GAMES = _profil.MINUTES_SIGMA_HALF_LIFE_GAMES
MINUTES_FIT_SEASON = _profil.MINUTES_FIT_SEASON
MINUTES_TEST_SEASON = _profil.MINUTES_TEST_SEASON
REALLOC_MINUTES_MAX = _profil.REALLOC_MINUTES_MAX
RATES_HALF_LIFE_GAMES = _profil.RATES_HALF_LIFE_GAMES
RATES_MIN_GAMES_PRIOR = _profil.RATES_MIN_GAMES_PRIOR
RATES_K_METHODE = _profil.RATES_K_METHODE
AVAILABILITY_P_PLAY = _profil.AVAILABILITY_P_PLAY
INJURY_REPORT_BASE_URL = _profil.INJURY_REPORT_BASE_URL
INJURY_REPORT_TZ = _profil.INJURY_REPORT_TZ
SLATE_TEMPLATE_DD_RATE_MIN = _profil.SLATE_TEMPLATE_DD_RATE_MIN
SLATE_TEMPLATE_MIN_GAMES = _profil.SLATE_TEMPLATE_MIN_GAMES
SLATE_SURGE_SEASON_MAX = _profil.SLATE_SURGE_SEASON_MAX
SLATE_SURGE_RATIO_MIN = _profil.SLATE_SURGE_RATIO_MIN
SLATE_SURGE_MIN_AFFICHE = _profil.SLATE_SURGE_MIN_AFFICHE
SEGMENT_ARCHETYPE = _profil.SEGMENT_ARCHETYPE
SEGMENT_MIN_MINUTES = _profil.SEGMENT_MIN_MINUTES
SEGMENT_MAX_MINUTES = _profil.SEGMENT_MAX_MINUTES
PREGAME_REALLOCATION = _profil.PREGAME_REALLOCATION
PREGAME_REALLOC_ALPHA = _profil.PREGAME_REALLOC_ALPHA
PREGAME_REALLOC_BETA = _profil.PREGAME_REALLOC_BETA
PREGAME_REALLOC_MODE = _profil.PREGAME_REALLOC_MODE
REFERENCE_SEASONS = _profil.REFERENCE_SEASONS
REPERAGE_MINUTES_HAUTES = _profil.REPERAGE_MINUTES_HAUTES
REPERAGE_MINUTES_POTENTIEL = _profil.REPERAGE_MINUTES_POTENTIEL
REPERAGE_SEUIL = _profil.REPERAGE_SEUIL



def saison_de(date) -> str:
    """Libellé de la saison d'une date (`date` : tout objet à `.year`/`.month`,
    ex. `pd.Timestamp`), selon le calendrier du profil de ligue."""
    debut = date.year if date.month >= SEASON_START_MONTH else date.year - 1
    if SEASON_LABEL_TWO_YEARS:
        return f"{debut}-{(debut + 1) % 100:02d}"
    return str(debut)


DATA_DIR = ROOT / "data" / LEAGUE
REPORTS_DIR = ROOT / "reports" / LEAGUE
COTES_DIR = ROOT / "cotes" / LEAGUE
DB_PATH = DATA_DIR / "ddvalue.duckdb"
# Base de référence historique, SÉPARÉE : la production lit toutes les saisons
# de DB_PATH, y ajouter l'historique changerait ses priors (DECISIONS 2026-10-11).
REFERENCE_DB_PATH = DATA_DIR / "reference.duckdb"

# --- Périmètre -------------------------------------------------------------
SEASON_TYPES = {"RS": "Regular Season"}  # playoffs exclus, comme côté NBA
# [DIAGNOSTIC] Présaison : base de référence seulement, jamais DB_PATH ni le
# modèle (pré-enregistrement §1, DECISIONS 2026-10-12). Tout lecteur filtre 'RS'.
REFERENCE_PRESEASON = ("PRE", "Pre Season")

# --- Seuils du marché ------------------------------------------------------
# [STRUCTUREL] Un double-double est pts/reb/ast >= 10, quelle que soit la
# ligue — c'est une définition, pas une mesure.
DD_THRESHOLD = 10
CATEGORIES = ("pts", "reb", "ast")

# [HÉRITÉ, point de départ] Seuil économique de value, fixé côté NBA sans
# regarder aucun marché (2 pt). Pas de raison a priori de le changer.
VALUE_THRESHOLD_PP = 2.0

# [HÉRITÉ, hypothèses NON mesurées] Grille d'overround plausible. AUCUNE
# valeur pour la WNBA n'a jamais été relevée, et il y a une raison
# STRUCTURELLE à ça : confirmé par l'auteur le 06/08/2026, Winamax n'affiche
# JAMAIS de cote "Non" sur le marché DD — on ne peut parier QUE sur le Oui.
# Ce n'est pas un trou de collecte, c'est le produit. Conséquence directe :
# `pricing.value.evaluate()` (dévigage Shin à deux cotes réelles) N'EST PAS
# UTILISABLE sur ce marché, ni maintenant ni en NBA. Depuis l'amendement du
# 01/10/2026, la règle de value n'utilise PAS cette grille :
# `pricing.value.cote_mini_prix_unique` (écart de 2 pt contre 1/cote brute,
# sur P(DD | joue) depuis le 03/10). `min_odds_for_value` renvoie 1/P sans
# cote Non et n'applique jamais le seuil : ne pas y revenir pour décider.
# Cette grille ne sert plus qu'au diagnostic (`odds_threshold_grid`,
# `run_slate.py`) ; l'overround réel reste non mesurable par dévigage.
OVERROUND_GRID = (1.04, 1.06, 1.08, 1.10, 1.12)

# --- Filtres d'échantillon -------------------------------------------------
MIN_MINUTES = 1.0           # [STRUCTUREL] exclut les DNP, générique

# [STRUCTUREL] Définition générique, indépendante de la ligue.
RELEVANT_P_MIN = 0.05
RELEVANT_P_MAX = 0.60

# --- Archétypes (dérivés du profil per-36, pas d'appel API supplémentaire) --
# [HÉRITÉ, À REVALIDER] Ces seuils viennent de la distribution des rôles en
# NBA. Le per-36 lui-même est indépendant de la durée du match (c'est déjà un
# taux normalisé), donc ce n'est PAS un problème d'échelle — mais la
# distribution des joueuses WNBA par poste/rôle n'a jamais été vérifiée
# contre ces seuils précis. Un pivot WNBA peut très bien avoir un profil
# reb36/ast36 différent d'un pivot NBA. À auditer avec un script proche de
# `analysis/exp0_dependence.py` avant de faire confiance à l'archétype qui en
# sort.
ARCHETYPE_AST36 = 6.0
ARCHETYPE_REB36 = 9.0

# --- Kill-switch -----------------------------------------------------------
# [HÉRITÉ, point de départ] Seuil de décision économique (pas un objet fitté
# sur données NBA à proprement parler) : écart minimal, en pts de proba,
# entre DD observé et DD sous indépendance conditionnelle aux minutes, pour
# juger la thèse structurelle vivante sur la population pertinente.
KILL_SWITCH_DELTA_PP = 1.5

# --- Forme récente, horloge calendaire d'ÉQUIPE (`recency.py`) -------------
# Testé (`scripts/sweep_form_rates.py`) : le calendrier d'équipe et une
# demi-vie courte n'amélioraient PAS le RMSE/ECE moyen des taux pts/reb/ast
# sur la saison de test — l'ancien mécanisme (matchs joués, demi-vie 15,
# encore utilisé par `walk_forward_rates`/`predict_slate`, le chemin
# post-hoc) restait au moins aussi bon. Vrai pour la prédiction MOYENNE,
# mais l'auteur a explicitement demandé de prioriser la détection des cas
# rares plutôt que la précision moyenne (cf. FORM_HALF_LIFE_RATES).

# --- Module minutes : dispersion -------------------------------------------
# [STRUCTUREL, conservé] Plancher anti-dégénérescence, générique — la logique
# (éviter des queues de distribution absurdement fines) ne dépend pas de la
# ligue. Valeur NBA conservée telle quelle par défaut, à revoir seulement si
# elle produit un comportement dégénéré en pratique.
MINUTES_SIGMA_FLOOR = 2.0

# --- Module minutes : élasticité de remplacement ---------------------------
# [HÉRITÉ, méthodologie conservée] Côté NBA, l'ajustement d'élasticité
# DÉGRADE la prédiction (RMSE 7,29 vs 7,17) — désactivé par défaut. Aucune
# raison a priori que la WNBA se comporte différemment, et le mécanisme
# structurel du biais (primary_rival choisit un max sur les données qui
# servent aussi à estimer) est indépendant de la ligue. Reste désactivé tant
# que ce n'est pas mesuré, pas juste copié en aveugle.
MINUTES_APPLY_ELASTICITY = False

# [HÉRITÉ, À RE-FIT] Nombre minimal de matchs par groupe pour un bump fiable.
MIN_GAMES_FOR_BUMP = 8

# [HÉRITÉ, À RE-FIT] Plancher économique sur l'IC95% du bump de minutes
# (comparaisons multiples). Valeur NBA conservée comme point de départ ; la
# logique (filtrer le bruit qui franchit zéro par hasard sur des milliers de
# paires testées) est générique, la magnitude ne l'est pas forcément.
MIN_BUMP_CI_LO_MINUTES = 2.0

# --- Module minutes : shrinkage des bumps ----------------------------------
# [STRUCTUREL, méthodologie] Le shrinkage empirique bayésien lui-même (pas sa
# magnitude) est une décision de méthode indépendante de la ligue : sans
# lui, sélectionner le meilleur bump par joueur sélectionne du bruit
# favorable (mesuré côté NBA, le mécanisme du biais ne dépend pas des
# données). Reste activé par défaut.
MINUTES_SHRINK_ENABLED = True

# [HÉRITÉ, À RE-FIT] Longueur de bloc du bootstrap, en matchs — CALIBRÉE côté
# NBA contre vérité connue (10 minimise le taux de faux positifs à 6,1 %).
# Cette calibration n'a aucune raison de transférer telle quelle : la
# longueur des séries d'absences et la dérive de rôle intra-saison sont des
# propriétés de la ligue, pas du calcul. Valeur NBA conservée comme point de
# départ SEULEMENT, à recalibrer avec le même protocole (générateur
# synthétique à bump vrai nul + absences groupées) sur données WNBA.
MINUTES_BOOT_BLOCK_GAMES = 10

# [HÉRITÉ, À RE-FIT] Plancher économique post-shrinkage. Dérivé côté NBA de
# la pente mesurée (3,94 pt de P(DD) par minute, segment `big` 20-34 min) —
# cette pente elle-même n'a jamais été mesurée en WNBA. Formule conservée
# (VALUE_THRESHOLD_PP / pente), valeur numérique à recalculer dès que
# `run_minutes_sensitivity.py`-équivalent aura tourné sur du réel WNBA.
MIN_BUMP_SHRUNK_MINUTES = 0.5


# --- Module minutes : réallocation après absence ----------------------------
# [ADAPTÉ, à vérifier] "10 matchs ~ trois semaines" côté NBA est un
# raisonnement CALENDAIRE (fréquence de matchs par semaine), pas une
# fraction de saison — donc peut-être transférable tel quel si le rythme de
# matchs WNBA est comparable. Non vérifié : conservé par défaut, à confirmer
# une fois des données de calendrier WNBA en base.
REALLOC_ROSTER_WINDOW = 10

# [HÉRITÉ, À RE-FIT] Part des matchs de la fenêtre pour compter dans
# l'effectif. Valeur NBA mesurée (sans elle, vacance médiane gonflée à la
# profondeur de banc normale) — mécanisme générique, magnitude à revérifier.
REALLOC_MIN_PLAY_RATE = 0.5

# [STRUCTUREL, confirmé] Statuts identiques au rapport NBA — vérifié le
# 05/08/2026 sur un vrai rapport WNBA (même PDF, mêmes statuts Out / Doubtful
# / Questionable / Probable / Available / Not Yet Submitted). Le POURCENTAGE
# de QUESTIONABLE qui jouent (38,9 % côté NBA, justifiant son exclusion ici)
# N'A PAS été mesuré côté WNBA — ensemble de statuts conservé par défaut,
# taux à re-vérifier avec `calibrate_p_play` dès que des rapports WNBA sont
# appariés à des box scores (le pipeline de collecte est déjà opérationnel,
# cf. INJURY_REPORT_BASE_URL plus bas).
REALLOC_STATUTS_ABSENTS = ("OUT", "DOUBTFUL")

# [STRUCTUREL, repli neutre] Valeurs de repli utilisées SEULEMENT quand
# `fit_alpha_beta` n'a pas encore de données. Conservées telles quelles :
# c'est un prior neutre par construction (alpha < 1 parce que la baseline
# inclut déjà des soirs à coéquipière absente), pas un résultat de mesure.
REALLOC_ALPHA_DEFAUT = 0.5
REALLOC_BETA_DEFAUT = 1.0

# [STRUCTUREL] Grille volontairement grossière, indépendante de la ligue.
REALLOC_BETA_GRID = (0.0, 0.5, 1.0, 2.0, 4.0)

# --- Module possessions ----------------------------------------------------
# [STRUCTUREL, conservé] poss = FGA - OREB + TOV + COEF * FTA. 0,44 approxime
# la part des lancers qui terminent réellement une possession sous les
# règles FIBA/NBA de lancers francs — la WNBA suit les mêmes règles de tirs
# francs que la NBA (2 lancers, and-one, techniques à part). Constante de
# règle du jeu, pas un paramètre fitté : conservée sans changement.
POSS_FTA_COEF = 0.44

# [HÉRITÉ, À RE-FIT] Repli du K de shrinkage du pace, utilisé seulement sans
# historique. Magnitude NBA conservée comme point de départ.
PACE_PRIOR_GAMES = 30.0

# --- Module rates ----------------------------------------------------------
# [HÉRITÉ, À RE-FIT] Repli du prior en possessions, sans historique.
RATES_PRIOR_POSS_DEFAUT = 400.0

# [HÉRITÉ, À RE-FIT] Poids du prior pour le facteur de rebonds concédés.
RATES_OPP_PRIOR_GAMES = 10.0

# [HÉRITÉ, méthodologie conservée] Côté NBA, cet ajustement DÉGRADE la
# calibration au seuil malgré un effet réel mesuré (15 % d'écart entre
# équipes) — parce que le facteur agrégé mélange OREB/DREB. Ce mécanisme est
# indépendant de la ligue : désactivé par défaut ici aussi, pas testé pour
# la WNBA, ne PAS réactiver sans mesure.
RATES_APPLY_OPP_REB = False

# --- Module marginals ------------------------------------------------------
# [STRUCTUREL] Garde-fous numériques génériques de la binomiale négative.
MARGINALS_PHI_MIN = 1.001
MARGINALS_MU_MIN = 1e-6

# [STRUCTUREL, seuil conservé TEL QUEL — lire l'avertissement] Nombre minimal
# de lignes pour calibrer phi/biais PAR ARCHÉTYPE plutôt que globalement.
# CE SEUIL N'EST PAS À BAISSER pour "faire rentrer" la WNBA dedans : c'est un
# garde-fou statistique (en dessous, une calibration par archétype est moins
# fiable qu'un repli global), pas un paramètre de league.
#
# RISQUE STRUCTUREL MAJEUR DU PORTAGE : une saison WNBA ne fait que ~5 400
# lignes joueur-match (saison 2025, vérifié) contre l'ordre de 24 000 en NBA
# — un peu plus de 4x moins. Réparties sur 4 archétypes, chacun tutoie ce
# seuil de 1000 avec UNE SEULE saison. Attendre un repli fréquent sur la
# matrice globale les premières saisons n'est pas un bug, c'est la
# conséquence directe d'un plus petit volume de données. Voir
# docs/archive/PORTAGE_WNBA.md.
MARGINALS_MIN_ROWS_ARCHETYPE = 1_000

# --- Module joint ----------------------------------------------------------
# [STRUCTUREL] Profondeur Monte-Carlo, indépendante de la ligue.
JOINT_N_SIMS = 20_000

# [STRUCTUREL, seuil conservé TEL QUEL — même avertissement que ci-dessus]
JOINT_MIN_ROWS_CORR = 1_000

# --- Rapport d'absence officiel ---------------------------------------------
# Réglages du client nba_api — génériques, servent les deux ligues via le
# même package (league_id seul distingue NBA/WNBA dans les appels).
NBA_TIMEOUT = 60
NBA_RETRIES = 4
NBA_SLEEP = 2.0

# --- Horloge locale -----------------------------------------------------------
# [OPÉRATIONNEL] Fuseau de la machine qui produit la liste et logue les paris
# (`predicted_at`, `placed_at` : heure locale naïve). Converti vers
# `INJURY_REPORT_TZ` pour savoir quelles versions du rapport existaient au
# moment du pari.
FUSEAU_LOCAL = "Europe/Paris"

# --- Suivi cumulé par joueur (`analysis.calibration.suivi_par_joueur`) -----
# [MÉTHODOLOGIQUE] Critère arbitré, DECISIONS 2026-10-01 « Critère du marqueur
# ★, et marqueur ✗ ». Marqueurs informatifs : n'entrent dans aucun calcul.
SUIVI_MIN_EVALUATIONS = 25
SUIVI_Z_SEUIL = 1.96

# --- Règle d'arrêt (`PRE_REGISTRATION_NBA.md` §4-§5, amendement du 03/10/2026) --
# [PROTOCOLE GELÉ] Aux jalons (200 paris papier, 300 réels), calibration rejetée
# si `calibration_test` donne p < ARRET_P_SEUIL ou si z <= -ARRET_Z_SEUIL
# (surestimation). Paris remboursés (VOID) exclus. Lu par `journal.etat_mesure`,
# qui affiche, ne décide rien.
ARRET_P_SEUIL = 0.05
ARRET_Z_SEUIL = 1.96

# --- Base de référence historique (`analysis/reference.py`) ------------------
# [DIAGNOSTIC, choix de l'auteur] Fenêtre de minutes réalisées, saisons
# antérieures incluses, poids d'une saison N−1 (N−2 = decay²), effectif minimal
# dans la fenêtre avant alerte. N'entrent dans aucun calcul de pari.
REFERENCE_WINDOW_MIN = 4.0
REFERENCE_PRIOR_SEASONS = 1
REFERENCE_DECAY = 0.5
REFERENCE_MIN_FENETRE = 8
# Comparateur de soirée (`run_reference_slate.py`) : écart signalé si
# |P_algo − DD%_ref| > REFERENCE_Z_ECART erreurs-types et n effectif suffisant.
REFERENCE_Z_ECART = 2.0
REFERENCE_MIN_NEFF = 15
# Onglet « À suivre » de la page joueurs (DECISIONS 2026-10-17), lecture
# personnelle : potentiel sur la saison en cours et les N précédentes,
# fenêtres de matchs récents, seuil par défaut des « habitués du DD » (filtre
# de la page), liste personnelle (un nom par ligne, `#` = commentaire).
REPERAGE_SAISONS_PRECEDENTES = 2
REPERAGE_FENETRES = (1, 2, 3, 5, 10)
REPERAGE_DD_HABITUE = 0.25
REPERAGE_LISTE_PATH = DATA_DIR / "a_suivre.txt"

DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
COTES_DIR.mkdir(parents=True, exist_ok=True)
