-- ---------------------------------------------------------------------------
-- dd-value : schéma DuckDB
-- ---------------------------------------------------------------------------

-- Box scores joueur-match (source : nba_api / LeagueGameLog, mode joueur)
CREATE TABLE IF NOT EXISTS player_game (
    season       VARCHAR NOT NULL,   -- '2023-24'
    season_type  VARCHAR NOT NULL,   -- 'RS' | 'PO'
    game_id      VARCHAR NOT NULL,
    game_date    DATE    NOT NULL,
    player_id    BIGINT  NOT NULL,
    player_name  VARCHAR,
    team_id      BIGINT,
    team_abbr    VARCHAR,
    opp_abbr     VARCHAR,
    is_home      BOOLEAN,
    wl           VARCHAR,
    minutes      DOUBLE,             -- arrondi à la minute dans LeagueGameLog
    pts   INTEGER, reb   INTEGER, oreb INTEGER, dreb INTEGER, ast INTEGER,
    stl   INTEGER, blk   INTEGER, tov  INTEGER, pf   INTEGER,
    fgm   INTEGER, fga   INTEGER, fg3m INTEGER, fg3a INTEGER,
    ftm   INTEGER, fta   INTEGER,
    plus_minus DOUBLE,
    ingested_at TIMESTAMP DEFAULT now(),
    PRIMARY KEY (game_id, player_id)
);

CREATE INDEX IF NOT EXISTS idx_pg_player_season ON player_game (player_id, season);
CREATE INDEX IF NOT EXISTS idx_pg_date          ON player_game (game_date);

-- Box scores équipe-match (pace, possessions, contexte) — utilisé à partir du
-- module `possessions`, ingéré dès maintenant car gratuit (1 appel / saison).
CREATE TABLE IF NOT EXISTS team_game (
    season      VARCHAR NOT NULL,
    season_type VARCHAR NOT NULL,
    game_id     VARCHAR NOT NULL,
    game_date   DATE    NOT NULL,
    team_id     BIGINT  NOT NULL,
    team_abbr   VARCHAR,
    opp_abbr    VARCHAR,
    is_home     BOOLEAN,
    wl          VARCHAR,
    minutes     DOUBLE,             -- 240 + 25 par prolongation
    pts INTEGER, reb INTEGER, oreb INTEGER, dreb INTEGER, ast INTEGER,
    tov INTEGER, fga INTEGER, fta INTEGER, fgm INTEGER,
    plus_minus DOUBLE,
    ingested_at TIMESTAMP DEFAULT now(),
    PRIMARY KEY (game_id, team_id)
);

-- Disponibilité déclarée des joueurs (rapport d'absence).
--
-- Volontairement SOURCE-AGNOSTIQUE : `source` distingue le rapport officiel
-- NBA d'un agrégateur ou d'une saisie manuelle, et `captured_at` horodate la
-- version. Le rapport officiel étant republié plusieurs fois par jour, un même
-- joueur a plusieurs lignes pour une même date : on garde tout, et on lit la
-- plus récente antérieure au moment de la décision. C'est ce qui permettra de
-- mesurer après coup ce que valait l'information du matin par rapport à celle
-- de 23h.
CREATE TABLE IF NOT EXISTS player_availability (
    game_date    DATE    NOT NULL,
    captured_at  TIMESTAMP NOT NULL,  -- horodatage de la VERSION du rapport
    source       VARCHAR NOT NULL,    -- 'nba_official' | 'manuel' | ...
    team_abbr    VARCHAR,
    player_name  VARCHAR NOT NULL,    -- tel qu'écrit par la source
    player_id    BIGINT,              -- résolu vers nba_api, NULL si non apparié
    status       VARCHAR NOT NULL,    -- OUT|DOUBTFUL|QUESTIONABLE|PROBABLE|AVAILABLE
    reason       VARCHAR,
    raw_line     VARCHAR,             -- trace brute, pour rejouer un parsing raté
    PRIMARY KEY (game_date, captured_at, source, player_name)
);

CREATE INDEX IF NOT EXISTS idx_avail_date ON player_availability (game_date, captured_at);

-- ---------------------------------------------------------------------------
-- Phase 0 : capture des cotes. Vide jusqu'à octobre, mais le schéma est figé
-- maintenant pour que le logging live démarre sans refonte.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS odds_snapshot (
    snapshot_id   BIGINT,
    captured_at   TIMESTAMP NOT NULL,
    book          VARCHAR   NOT NULL,   -- 'winamax' | 'unibet' | 'betclic'
    sport         VARCHAR   NOT NULL,
    game_ref      VARCHAR,              -- clé de rapprochement vers game_id
    tipoff_at     TIMESTAMP,
    player_ref    VARCHAR,
    market        VARCHAR   NOT NULL,   -- 'DD' | 'PTS_OU' | 'REB_OU' | 'AST_OU'
    line          DOUBLE,               -- 9.5 pour les O/U, NULL pour le DD
    side          VARCHAR,              -- 'YES'|'NO'|'OVER'|'UNDER'
    odds          DOUBLE    NOT NULL,
    is_closing    BOOLEAN   DEFAULT FALSE,
    max_stake     DOUBLE,
    raw           JSON
);

CREATE INDEX IF NOT EXISTS idx_odds_key ON odds_snapshot (game_ref, player_ref, market, captured_at);

-- Journal de paris (papier puis réel). Le champ `is_paper` sépare les deux.
CREATE TABLE IF NOT EXISTS bet (
    bet_id        BIGINT PRIMARY KEY,
    placed_at     TIMESTAMP NOT NULL,
    is_paper      BOOLEAN   NOT NULL DEFAULT TRUE,
    book          VARCHAR,
    game_ref      VARCHAR,
    player_ref    VARCHAR,
    market        VARCHAR,
    side          VARCHAR,
    odds_taken    DOUBLE,
    odds_closing  DOUBLE,
    stake_units   DOUBLE,
    p_model       DOUBLE,             -- depuis le 03/10/2026 : P(DD | joue), lu dans la liste pré-match
    p_market_dev  DOUBLE,             -- depuis le 01/10/2026 : 1/cote brute (un seul prix), plus Shin
    edge          DOUBLE,
    result        VARCHAR,            -- 'WIN'|'LOSE'|'VOID'|NULL
    pnl_units     DOUBLE,
    model_version VARCHAR,
    notes         VARCHAR
);

-- CLV : le KPI de pilotage. Vue plutôt que colonne, pour rester recalculable.
CREATE OR REPLACE VIEW bet_clv AS
SELECT
    bet_id, placed_at, is_paper, market, odds_taken, odds_closing,
    (1.0 / odds_closing) - (1.0 / odds_taken)              AS clv_prob,
    (odds_taken / odds_closing) - 1.0                       AS clv_pct
FROM bet
WHERE odds_closing IS NOT NULL AND odds_taken IS NOT NULL;

-- ---------------------------------------------------------------------------
-- Historique des listes pré-match : une ligne par (soirée, joueuse) évaluée
-- par `run_slate_pregame.py`, mise à jour avec le résultat réel une fois le
-- match joué (`run_slate_bilan.py`). Existe séparément de `bet` : ceci trace
-- TOUTE l'évaluation (calibration sur l'ensemble des joueuses), `bet` ne
-- trace que ce qui a été réellement (ou fictivement) misé. Ajouté le
-- 06/08/2026 à la demande de l'auteur — « garder un historique qu'on met à jour
-- après chaque carte jouée ».
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS slate_prediction (
    slate_date       DATE      NOT NULL,
    player_id        BIGINT    NOT NULL,
    player_name      VARCHAR,
    team_id          BIGINT,
    team_abbr        VARCHAR,
    opp_team_id      BIGINT,
    opp_abbr         VARCHAR,
    archetype        VARCHAR,
    status           VARCHAR,             -- statut du rapport d'absence, si connu
    p_joue           DOUBLE,
    minutes_prevues  DOUBLE,
    sigma_minutes    DOUBLE,
    p_dd             DOUBLE,
    p_dd_joue        DOUBLE,              -- P(DD | joue) : base de la règle de value (pari remboursé si non-partant, 03/10/2026)
    p_dd_indep       DOUBLE,
    ecart_pt         DOUBLE,
    p_pts            DOUBLE,               -- proba marginale (indépendante) d'atteindre 10+ pts
    p_reb            DOUBLE,               -- idem, rebonds -- décompose QUELLE catégorie porte p_dd
    p_ast            DOUBLE,               -- idem, passes
    pred_pts         DOUBLE,               -- compteur attendu (moyenne simulée, biais inclus)
    pred_reb         DOUBLE,               -- idem, rebonds
    pred_ast         DOUBLE,               -- idem, passes
    taux_dd_saison   DOUBLE,               -- taux de DD RÉEL sur la saison (référence "habituelle")
    decrochage       BOOLEAN,              -- p_dd (forme récente) >> taux_dd_saison, cf. config.SLATE_SURGE_*
    cote_mini        DOUBLE,               -- 1/(P(DD | joue) - 0,02), règle à un seul prix
    cote_carte       DOUBLE,               -- cote affichée par l'opérateur, si fournie
    is_value         BOOLEAN,
    source_odds_file VARCHAR,
    model_version    VARCHAR,              -- hash git court, pour savoir quel code a produit ceci
    predicted_at     TIMESTAMP DEFAULT now(),
    -- rempli après coup par run_slate_bilan.py, une fois le match joué
    minutes_reel     DOUBLE,
    pts_reel         INTEGER,
    reb_reel         INTEGER,
    ast_reel         INTEGER,
    dd_reel          BOOLEAN,
    bilan_at         TIMESTAMP,
    PRIMARY KEY (slate_date, player_id)
);

CREATE INDEX IF NOT EXISTS idx_slate_pred_date ON slate_prediction (slate_date);
-- Bases créées avant le 03/10/2026 : colonne ajoutée en place (NULL sur l'historique).
ALTER TABLE slate_prediction ADD COLUMN IF NOT EXISTS p_dd_joue DOUBLE;

-- ---------------------------------------------------------------------------
-- Vue de travail pour l'Expérience 0
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW player_game_flags AS
SELECT
    *,
    (pts >= 10)::INTEGER AS f_pts,
    (reb >= 10)::INTEGER AS f_reb,
    (ast >= 10)::INTEGER AS f_ast,
    ((pts >= 10)::INTEGER + (reb >= 10)::INTEGER + (ast >= 10)::INTEGER) AS n_cat,
    (((pts >= 10)::INTEGER + (reb >= 10)::INTEGER + (ast >= 10)::INTEGER) >= 2)::INTEGER AS f_dd
FROM player_game;
