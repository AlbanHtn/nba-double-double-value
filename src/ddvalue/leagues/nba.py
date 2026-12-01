"""Profil NBA. Valeurs et commentaires repris de la `config.py` de `DxD_algo`
(archivé) le 29/09/2026, pour que `DDVALUE_LEAGUE=nba` reproduise ses sorties.
Constantes sans équivalent dans `DxD_algo` : marquées [NBA = DxD_algo]
(mécanisme WNBA neutralisé) ou [HÉRITÉ WNBA, non mesuré].
"""

LEAGUE_LABEL = "NBA"   # préfixe des cartes de cotes

# --- Ligue -------------------------------------------------------------
# [STRUCTUREL] nba_api : "00" = NBA. `DxD_algo` n'en passait aucun (valeur
# par défaut du client, "00") ; explicite depuis la fusion.
LEAGUE_ID = "00"

# [STRUCTUREL] Mot-clé -> `team_abbr` de `team_game` (30 abréviations vérifiées
# en base le 29/09/2026, stables de 2023-24 à 2025-26). Clé sur le SURNOM, pas
# la ville comme en WNBA : « los angeles » désigne deux équipes (LAL, LAC). Le
# rapprochement se fait par sous-chaîne dans l'ordre du dict (cf.
# `run_slate_pregame.resoudre_equipe`) : « hornets » avant « nets ». Jamais
# utilisé sur une vraie carte NBA à ce jour — à valider avec la liste
# pré-match NBA (ETAT_NBA §4, n° 4).
CITY_TO_ABBR = {
    "hawks": "ATL", "celtics": "BOS", "hornets": "CHA", "nets": "BKN",
    "bulls": "CHI", "cavaliers": "CLE", "mavericks": "DAL", "nuggets": "DEN",
    "pistons": "DET", "warriors": "GSW", "rockets": "HOU", "pacers": "IND",
    "clippers": "LAC", "lakers": "LAL", "grizzlies": "MEM", "heat": "MIA",
    "bucks": "MIL", "timberwolves": "MIN", "pelicans": "NOP", "knicks": "NYK",
    "thunder": "OKC", "magic": "ORL", "76ers": "PHI", "suns": "PHX",
    "trail blazers": "POR", "kings": "SAC", "spurs": "SAS", "raptors": "TOR",
    "jazz": "UTA", "wizards": "WAS",
}

# --- Périmètre -------------------------------------------------------------
# 2026-27 ajoutée le 03/10/2026, avant le soir d'ouverture (DECISIONS) : la
# liste pré-match refuse toute soirée hors SEASONS depuis l'audit (M2).
SEASONS = ["2023-24", "2024-25", "2025-26", "2026-27"]

# [STRUCTUREL] Calendrier : une date appartient à la saison qui commence en
# août de son année ou de la précédente (« 2026-10-21 » -> « 2026-27 »). Fixe
# la saison d'une soirée À VENIR, que la base ne peut pas donner : la veille du
# match d'ouverture, le dernier match en base est encore celui d'avril
# (audit 2026-10, C4). Cf. `config.saison_de`.
SEASON_START_MONTH = 8
SEASON_LABEL_TWO_YEARS = True

# --- Filtres d'échantillon -------------------------------------------------
MIN_GAMES_PLAYER_SEASON = 20  # stabilité des marginales par joueur-saison

# --- Archétypes (dérivés du profil per-36, pas d'appel API supplémentaire) --
# [NBA = DxD_algo] None : prior de shrinkage groupé par ARCHÉTYPE, comme dans
# `DxD_algo` et comme pour tous les rapports `reports/nba/exp0_*`. Les bandes
# d'usage sont un correctif mesuré sur la WNBA seule (DECISIONS.md,
# 2026-09-29) : à mesurer sur NBA avant de les activer ici.
SHRINKAGE_USAGE_BANDS = None

# --- Modèle M1 : effet des minutes ----------------------------------------
# Base spline linéaire par morceaux sur l'écart de minutes au sein du
# joueur-saison (d = minutes_match - minutes_moyennes_joueur_saison).
MINUTES_KNOTS = (-8.0, -4.0, 0.0, 4.0, 8.0)

# --- Module minutes : baseline de rotation ---------------------------------
# Demi-vie de la pondération par récence, en NOMBRE DE MATCHS (pas en jours :
# les matchs ne sont pas espacés régulièrement et les back-to-back fausseraient
# une pondération calendaire).
MINUTES_HALF_LIFE_GAMES = 15

# Nombre de matchs de la saison en cours à partir duquel on cesse de s'appuyer
# sur la saison précédente. Le mélange est w = n / (n + K) : à n = K le poids
# est de moitié. K = 10 place la bascule vers la mi-novembre (chemin
# rétrospectif `walk_forward` ; le chemin pré-match utilise
# FORM_PRIOR_WEIGHT_GAMES, cf. audit 2026-10 C2 et M1), ce qui laisse le
# prior porter le début de saison sans l'imposer jusqu'en janvier.
MINUTES_PRIOR_WEIGHT_GAMES = 10.0

# --- Forme récente, horloge calendaire d'ÉQUIPE (`recency.py`) -------------
# [MESURÉ NBA, 04/10/2026 — audit M1, DECISIONS] Chemin pré-match (`recency.py`,
# celui de la liste du soir). Les valeurs WNBA héritées (demi-vie 2 matchs
# d'équipe, prior 3, taux 3,5, élargissement de sigma 0,6) ont été REJETÉES sur
# 2025-26 (`reports/nba/pregame_backtest_report.txt`) : segment big 20-34,
# matchs 1-15, biais +3,25 pt [+0,14 ; +6,15] ; là où la forme pousse P de
# +2 pt, surestimation de +4,81 pt [+3,11 ; +6,70]. Remplacées par la mémoire
# longue du chemin `walk_forward` NBA, mesurée calibrée (+1,75 pt
# [−1,60 ; +4,80] en début de saison, −0,14 pt ensuite). Valeurs EXACTES du
# bras mesuré : taux « quasi cumulés » par demi-vie 1e9 (l'horloge d'équipe
# n'accepte pas None) ; FORM_HALF_LIFE_LONG et FORM_PRESENCE_WINDOW inertes
# ici (FORM_SHORT_WEIGHT = 1, élargissement à 0).
FORM_HALF_LIFE_SHORT = 15.0
FORM_HALF_LIFE_LONG = 10.0
FORM_SHORT_WEIGHT = 1.0
FORM_PRIOR_WEIGHT_GAMES = 10.0
FORM_PRESENCE_WINDOW = 10
FORM_PRESENCE_SIGMA_BOOST = 0.0
FORM_HALF_LIFE_RATES = 1e9

# --- Module minutes : dispersion -------------------------------------------
# Bandes de niveau pour le prior d'écart-type. La dispersion décroît nettement
# avec le temps de jeu : mesuré sur 2025-26, ~8,2 min d'écart-type pour une
# baseline de 15-20 min contre ~5,4 min au-delà de 35. Un titulaire installé
# joue ses minutes, un joueur de rotation oscille avec le déroulé du match.
MINUTES_SIGMA_LEVEL_BANDS = [0, 10, 15, 20, 25, 30, 35, 48]

# La dispersion demande plus de matchs à estimer que la moyenne : un écart-type
# converge plus lentement qu'une moyenne. D'où un poids de prior et une
# demi-vie plus élevés que MINUTES_PRIOR_WEIGHT_GAMES / MINUTES_HALF_LIFE_GAMES.
MINUTES_SIGMA_PRIOR_GAMES = 20.0

MINUTES_SIGMA_HALF_LIFE_GAMES = 20

# --- Module minutes : élasticité de remplacement ---------------------------
# Saison d'entraînement vs saison tenue à l'écart pour le backtest du module
# minutes — cohérent avec la discipline de validation temporelle du reste du
# projet (jamais de fuite du futur vers le passé).
#
# UNE SEULE saison d'entraînement, la plus récente avant le test. Pooler
# plusieurs saisons produisait des clés (player_id, team_id) dupliquées dans
# les lookups de baseline et de rival, silencieusement résolues par « la
# dernière gagne » (bug 2). C'est aussi le bon choix sur le fond : un roster
# et une hiérarchie de rotation d'il y a deux ans n'informent qu'assez peu la
# répartition des minutes de cette année.
MINUTES_FIT_SEASON = "2024-25"
MINUTES_TEST_SEASON = "2025-26"

# --- Module minutes : réallocation après absence ----------------------------
# Plafond de minutes d'un joueur sur un match. 42 plutôt que 48 : personne ne
# joue l'intégralité d'un match, et laisser la réallocation pousser un pivot à
# 48 minutes produirait des probabilités absurdes sur exactement les cas qu'on
# vise.
REALLOC_MINUTES_MAX = 42.0

# --- Module rates ----------------------------------------------------------
# [NBA = DxD_algo] None : somme cumulée à poids égal des compteurs de la
# saison (`walk_forward_rates`), comme dans `DxD_algo`. La décroissance de
# récence est un mécanisme WNBA (06/08/2026), à mesurer sur NBA avant de
# l'activer ici.
RATES_HALF_LIFE_GAMES = None

# Nombre minimal de matchs pour qu'un joueur-saison entre dans l'estimation
# du K. En dessous, son taux est trop bruité et gonflerait la variance inter,
# ce qui sous-estimerait K et donc le shrinkage.
RATES_MIN_GAMES_PRIOR = 20
# Méthode du poids du prior des taux : 'inter' (historique, dispersion entre
# joueurs) ou 'saison' (variation d'un joueur d'une saison à l'autre, le bon
# K quand le prior est sa saison précédente). Candidat en mesure (audit
# Avdija, DECISIONS 2026-10-23) : production inchangée tant qu'il n'est pas
# mesuré.
RATES_K_METHODE = "inter"

# --- Disponibilité (rapport d'absence) -------------------------------------
# Probabilité de jouer associée à chaque statut du rapport officiel NBA.
#
# MESURÉ le 02/08/2026 par `ingest.availability.calibrate_p_play` sur la
# saison 2025-26 complète (164 dates, 89 582 lignes appariées à un box score),
# autorisé par `03_PRE_REGISTRATION.md` §7. Remplace les a priori qui
# tenaient jusque-là (0.02 / 0.25 / 0.50 / 0.80 / 0.98) : DOUBTFUL en
# particulier était surestimé d'un facteur ~10 (mesuré 2,3 %, pas 25 %) —
# cohérent avec le relevé ponctuel du 12 avril qui trouvait déjà DOUBTFUL et
# OUT à 0 %. AVAILABLE mesure sous le prior (86 % contre 98 %) : la population
# « available » du rapport est dominée par des joueurs de rotation courte
# (two-way, sortie de blessure récente) qui prennent un DNP-coach plus souvent
# qu'un titulaire jamais listé — spot-check manuel, pas un artefact de parsing.
#
#     statut          n      p_joue mesuré   ancien a priori
#     OUT          10 483    0,08 %           2 %
#     DOUBTFUL        133    2,26 %           25 %
#     QUESTIONABLE     747   49,26 %          50 %
#     PROBABLE         254   90,94 %          80 %
#     AVAILABLE      1 941   85,83 %          98 %
#
# Réserve : chaque ligne est un (joueur, date), pas un joueur — un même joueur
# revient plusieurs dizaines de fois par statut habituel, la corrélation
# intra-joueur n'est pas corrigée ici (pas de bootstrap par grappe, contrairement
# à `MINUTES_BOOT_BLOCK_GAMES`). Les écarts mesurés sont assez larges (facteur
# ~10 sur DOUBTFUL) pour survivre à cette réserve, mais la décimale ne doit pas
# être sur-interprétée. OUT et DOUBTFUL sont arrondis à 0.01/0.03 plutôt qu'à
# la valeur mesurée brute — même logique que pour QUESTIONABLE : ne jamais
# traiter un statut incertain comme un 0 ou un 1 strict.
#
# AVAILABLE PLAFONNÉ À PROBABLE (0,90), PAS À SA VALEUR MESURÉE (0,858).
# Décision prise le 02/08/2026 : les deux IC95% se touchent à peine (PROBABLE
# [87,4 ; 94,5], AVAILABLE [84,3 ; 87,4], n=254 et n=1941) sans correction de
# la corrélation intra-joueur — l'écart mesuré est à la limite du bruit. Coder
# en dur une inversion sémantique (« disponible » jouerait moins qu'un statut
# incertain) est moins défendable que d'imposer l'ordre attendu : disponibilité
# croissante -> P(joue) croissante, jamais décroissante. `p_play` en dépend
# (cf. test_availability_synthetic.py §7). Valeur retenue 0.91 (pas 0.90 pile) :
# `p_play` exige une inégalité stricte, pas une égalité avec PROBABLE.
#
# NOT_SUBMITTED n'est PAS « pas de blessé » : c'est une équipe qui n'a pas
# encore déclaré. Aucune ligne joueur n'est produite pour ce statut par le
# parseur (il s'applique à l'équipe entière), donc pas de mesure possible —
# reste un a priori. Idem : traité comme disponible faute de mieux.
AVAILABILITY_P_PLAY = {
    "OUT": 0.01,
    "DOUBTFUL": 0.03,
    "QUESTIONABLE": 0.49,
    "PROBABLE": 0.90,
    "AVAILABLE": 0.91,
    "NOT_SUBMITTED": 0.95,
}

# --- Rapport d'absence officiel ---------------------------------------------
# [STRUCTUREL] Rapport d'absence officiel NBA. Était en dur dans
# `DxD_algo/src/ddvalue/ingest/availability.py` (BASE_URL).
INJURY_REPORT_BASE_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_"

# [STRUCTUREL] Fuseau des versions du rapport d'absence : `captured_at` est
# l'heure que la ligue donne à la version (heure de l'Est), cf.
# `run_ingest_availability.horodatage`. Le journal la compare à l'heure du pari.
INJURY_REPORT_TZ = "America/New_York"

# --- Gabarit de carte pré-match (`prep_slate_template.py`) -----------------
# [HÉRITÉ WNBA, non mesuré] Gabarit de carte : brique WNBA absente de
# `DxD_algo`, valeurs copiées telles quelles. Aucun rapport NBA n'en dépend.
SLATE_TEMPLATE_DD_RATE_MIN = 0.02
SLATE_TEMPLATE_MIN_GAMES = 3

# --- Signal de décrochage (`run_slate_pregame.py`) --------------------------
# [HÉRITÉ WNBA, non mesuré] Signal de décrochage : même statut.
SLATE_SURGE_SEASON_MAX = 0.05
SLATE_SURGE_RATIO_MIN = 2.0
SLATE_SURGE_MIN_AFFICHE = 0.03

# --- Périmètre gelé du journal des paris (`journal.py`) ---------------------
# [GELÉ] docs/PRE_REGISTRATION_NBA.md §1 : segment cible `big`, 20-34 minutes
# prévues. Était en dur dans `journal.py` ; la référence reste le document gelé,
# toute modification passe par un amendement daté, jamais par ce fichier seul.
SEGMENT_ARCHETYPE = "big"
SEGMENT_MIN_MINUTES = 20.0
SEGMENT_MAX_MINUTES = 34.0

# --- Réallocation dans le chemin pré-match (audit M5, étape 2) --------------
# [MESURÉ NBA, 04/10/2026 — ADOPTÉ] Backtest avec / sans sur 2025-26
# (`reports/nba/realloc_backtest_report.txt`) : joueur-soirs dont un titulaire
# du même archétype est déclaré absent, y − P +1,23 -> +0,86 pt (minutes
# manquées +1,41 -> +0,43) ; segment calibré (p = 0,48). RÉSERVE : la vacance
# de référence nulle n'ajoute que des minutes -> calibration de l'ENSEMBLE
# rejetée (p 0,060 -> 0,005, biais −0,35 -> −0,55 pt). Version symétrique à
# mesurer sur 2026-27 (DECISIONS). Paramètres fixés AVANT la mesure : alpha, beta
# et mode = ceux calibrés sur 2024-25 par `fit_alpha_beta`
# (`reports/nba/reallocation_report.txt`), hors échantillon pour un test sur
# 2025-26. Absents = déclarés OUT/DOUBTFUL ET en rotation ; vacance de
# référence nulle (cf. `reallocation.bonus_pregame`).
PREGAME_REALLOCATION = True
PREGAME_REALLOC_ALPHA = 0.156
PREGAME_REALLOC_BETA = 2.0
PREGAME_REALLOC_MODE = "marge"

# --- Base de référence historique (`analysis/reference.py`) ------------------
# [DIAGNOSTIC] Saisons de la base séparée `reference.duckdb` (DECISIONS
# 2026-10-11) : n'entrent jamais dans le modèle.
REFERENCE_SEASONS = [f"{a}-{(a + 1) % 100:02d}" for a in range(2015, 2026)]
# [DIAGNOSTIC, choix du 17/10] Onglet « À suivre » de la page joueurs : un
# match à >= MINUTES_HAUTES min = « il a eu les minutes » ; potentiel lu à
# MINUTES_POTENTIEL min. Lecture personnelle, aucun calcul de pari.
REPERAGE_MINUTES_HAUTES = 28.0
REPERAGE_MINUTES_POTENTIEL = 30.0
# [DIAGNOSTIC, mesuré, `run_reperage_seuil_eval.py`, DECISIONS 2026-10-19 et
# 2026-10-20] Cote seuil de l'onglet, par fenêtre RETENUE par la mesure :
# minutes ~ N(b0 + b1·fenêtre + b2·période, sigma), taux par catégorie
# c1·fenêtre + c2·période, table isotonique (P aux 21 points 0 ... 1),
# p_max = plafond de la zone mesurée (au-delà de 85 % brut, moins de 160
# matchs par tranche de 2,5 pt, DD observé plat). Fenêtre absente = pas de cote.
REPERAGE_SEUIL = {
    1: {"minutes": (1.7203, 0.4815, 0.4502), "sigma": 6.7349,
        "taux": ((0.0832, 0.9417), (0.0622, 0.9376), (0.1012, 0.9247), (0.0209, 0.9580), (0.0331, 0.9064)),
        "table": (0.0000, 0.0609, 0.1010, 0.1491, 0.1935, 0.2386, 0.3156, 0.3289, 0.3828, 0.4462, 0.4783,
                  0.5525, 0.6142, 0.6257, 0.7345, 0.7600, 0.7609, 0.8138, 0.8138, 0.8462, 1.0000),
        "p_max": 0.85},
    2: {"minutes": (1.4480, 0.6114, 0.3306), "sigma": 6.5677,
        "taux": ((0.1539, 0.8692), (0.1127, 0.8869), (0.1829, 0.8404), (0.0400, 0.9390), (0.0584, 0.8820)),
        "table": (0.0000, 0.0569, 0.1039, 0.1519, 0.1948, 0.2507, 0.2933, 0.3588, 0.3889, 0.4429, 0.4853,
                  0.5615, 0.5812, 0.6606, 0.7049, 0.7473, 0.7907, 0.8242, 0.8242, 0.9091, 1.0000),
        "p_max": 0.85},
    3: {"minutes": (1.3500, 0.6752, 0.2702), "sigma": 6.5290,
        "taux": ((0.2102, 0.8117), (0.1561, 0.8434), (0.2469, 0.7744), (0.0536, 0.9254), (0.0833, 0.8581)),
        "table": (0.0000, 0.0562, 0.1061, 0.1453, 0.1953, 0.2430, 0.3058, 0.3363, 0.4005, 0.4624, 0.5160,
                  0.5638, 0.5938, 0.6697, 0.7135, 0.7470, 0.8326, 0.8376, 0.8376, 0.9129, 1.0000),
        "p_max": 0.85},
    5: {"minutes": (1.3091, 0.7411, 0.2054), "sigma": 6.5505,
        "taux": ((0.2967, 0.7234), (0.2235, 0.7758), (0.3454, 0.6729), (0.0741, 0.9049), (0.1271, 0.8160)),
        "table": (0.0000, 0.0596, 0.1009, 0.1472, 0.2039, 0.2454, 0.3085, 0.3487, 0.3745, 0.4482, 0.4952,
                  0.5662, 0.6188, 0.6556, 0.7231, 0.7395, 0.8182, 0.8449, 0.8449, 1.0000, 1.0000),
        "p_max": 0.85},
    10: {"minutes": (1.4253, 0.8116, 0.1294), "sigma": 6.6838,
        "taux": ((0.4470, 0.5702), (0.3470, 0.6520), (0.4950, 0.5194), (0.1308, 0.8484), (0.2108, 0.7349)),
        "table": (0.0000, 0.0596, 0.1091, 0.1473, 0.1862, 0.2403, 0.3081, 0.3562, 0.4031, 0.4445, 0.5420,
                  0.5500, 0.6229, 0.6828, 0.7319, 0.7319, 0.8083, 0.8489, 0.8538, 1.0000, 1.0000),
        "p_max": 0.85},
}
