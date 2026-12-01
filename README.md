# nba-double-double-value

Public snapshot of a private research repository developed from July to November 2026.

A probability engine for NBA and WNBA double-doubles, trained on box scores only, built
to test one claim under a frozen protocol: can a model price the double-double market
better than the bookmaker?

**TL;DR**

- **What it does:** estimates the probability of a double-double for each NBA / WNBA
  player from box scores, through a causal chain from availability to joint counts, and
  compares it with Winamax's single "Yes" price under a pre-registered rule.
- **Rigour:** known-truth synthetic tests before any real data, a temporal-leakage test
  that falsifies the whole future, and a protocol pre-registered before any odds were
  seen.
- **Honest result:** no edge demonstrated at this stage. Early-season calibration is
  rejected and the market beats the model on log loss so far.

> **Pre-registered paper trading, no financial results claimed.**
> Every number below is a model or protocol measurement, quoted from `docs/` and
> `reports/`. Nothing in this repository is a betting record.

## The question

A double-double (DD) means reaching 10 or more in two of points, rebounds and assists.
French operators quote it as a player prop. The market has **one price only**:
Winamax shows a "Yes" price and never a "No" price, on both NBA and WNBA. This was
checked on the product on 06/08/2026 (`docs/DECISIONS.md`). That rules out standard
devigging (Shin needs both sides), and the real overround can never be measured on this
market.

So the decision rule works on the raw implied probability, margin included:

```
bet  iff  odds_yes >= 1 / (P_model(DD) - 0.02)
```

This is `pricing.value.cote_mini_prix_unique()`, adopted as a dated amendment to the
pre-registration on 01/10/2026. The frozen scope is the `big` archetype, 20–34 projected
minutes.

## Approach

A causal chain. Each arrow is a module that can be tested on its own:

```
availability → minutes → possessions → rates → counts → joint → P(DD) → value
```

| Stage | Module |
|---|---|
| availability (official injury report, P(plays) by status) | `ingest/availability.py` |
| minutes (elasticity, rotation, reallocation after an absence) | `minutes/` |
| possessions (pace) | `possessions/` |
| per-player rates with shrinkage priors and recency | `rates/`, `recency.py` |
| marginal counts (overdispersed) | `marginals/` |
| joint distribution of pts / reb / ast (copula, Monte Carlo) | `joint/` |
| market comparison | `pricing/` |

The code is split into two blocks, and the split is a hard rule:

- **Block A, the probability engine** (`analysis/`, `minutes/`, `possessions/`, `rates/`,
  `marginals/`, `joint/`, `recency.py`). It is trained and validated on box scores
  only and **never reads odds**.
- **Block B, the market comparator** (`pricing/`). It reads a price at inference time
  only and learns nothing.

One codebase serves both leagues. `DDVALUE_LEAGUE` (`nba` by default, or `wnba`) selects
a profile in `src/ddvalue/leagues/<league>.py`. A mechanism that was measured on one
league stays neutralised in the other league's profile until it has been measured there.

**Stack:** Python 3.12, DuckDB, pandas, NumPy, SciPy, statsmodels, nba_api (box scores),
pypdf (official injury reports).

## Rigour

- **Known-truth tests before real data.** Each mechanism first runs on synthetic data
  whose answer is known by construction (`scripts/test_*_synthetic.py`), and only then
  on real data.
- **Temporal leakage test.** The test falsifies the entire future and requires the past
  not to move by a single digit. It caught three separate bugs.
- **Bugs found by tests, not by review.** Nine bugs so far across the two leagues. Two of
  them fabricated or destroyed exactly the signal being looked for.
- **ECE against its null reference, never against zero.** A perfectly calibrated model
  shows about 1.8 pt of ECE on 2,000 rows and 0.3 pt on 26,000. All calibration goes
  through `analysis.calibration.calibration_test`. Comparing to zero once reversed a
  whole conclusion.
- **Pre-registration.** The trigger rule, stake, phases and stop rules were frozen
  before any odds were seen: dated 28/07/2026, committed and tagged on 30/07/2026 in a
  private repository (`docs/PRE_REGISTRATION_NBA.md`). Changes are
  dated amendments only. Since 01/10/2026 the stop rule is a calibration test: at 200
  paper bets, `p < 0.05` means no move beyond paper. ROI is reported but never drives a
  decision: at odds of 2.0, telling a +3 % ROI apart from zero takes about 4,400 bets.
- **Hypotheses falsified by measurement, and dropped.** Three plausible refinements were
  measured and abandoned:
  - per-possession rates instead of per-36: 0.45 % RMSE gain, predictions correlated at
    0.996;
  - an opponent rebounding adjustment: it degraded calibration at the threshold;
  - a compositional FGA → FG → 3P → FT model for points: no gain.
- **Kill-switch before building.** Experiment 0 asked whether pts / reb / ast dependence
  survives conditioning on minutes, before the joint model was built.
- **Deterministic outputs.** Experiment 0 reruns are byte-identical across hash seeds,
  so non-regression checks compare outputs bit for bit.

## Model results

Sources: `reports/nba/`, `reports/wnba/`, `docs/DECISIONS.md`, `docs/ETAT_*.md`.

**Experiment 0, dependence beyond independence** (NBA, 75,652 player-games, 1,345
player-seasons, `reports/nba/exp0_report.txt` and `exp0_big_refit_report.txt`):

| | Δ P(DD) observed − independent |
|---|---|
| unconditional, relevant population | +5.78 pt |
| conditional on minutes, relevant population | +1.48 pt (74.4 % explained by minutes) |
| conditional, `big` segment (bootstrap 95 % CI) | +3.34 pt [+2.57 ; +4.09], n = 5,532 |

The aggregate falls below the 1.5 pt kill-switch, so the verdict is KILL. The scope was
narrowed to the `big` segment. The structural edge alone triggers **zero** bets (0 of 66
players above the 2 pt threshold, 12/04/2026). The WNBA repeats the pattern: KILL on
14,379 player-games (`docs/ETAT_WNBA.md`, `reports/wnba/exp0_verdict.json`).

**Pre-game path backtest M1** (NBA 2025-26, 164 nights, 53,302 rows,
`reports/nba/pregame_backtest_report.txt`). Segment `big` 20–34 min, team games 1–15:

| arm | n | ECE (null reference) | p | bias P − y (cluster 95 % CI) | verdict |
|---|---|---|---|---|---|
| (a) recency parameters inherited from WNBA | 453 | 4.08 pt (4.34) | 0.557 | +3.25 pt [+0.14 ; +6.15] | rejected |
| (b) long memory | 457 | 2.23 pt (4.31) | 0.973 | +1.75 pt [−1.60 ; +4.80] | not rejected, **in production** |

The criteria were fixed before the run. For the rest of the season (games 16+), arm (b)
gives n = 1,986, p = 0.922, bias −0.14 pt [−2.22 ; +1.87].

**Minutes model:** RMSE 7.17 min. The 50 / 80 / 95 % prediction intervals cover 51.2 /
82.0 / 95.2 % of outcomes (`docs/ETAT_NBA.md`).

**First live nights, paper only** (2026-27, four nights, `docs/DECISIONS.md` 24/10/2026).
These are descriptive figures, not conclusions:

- Calibration over every player who played (n = 296) is **rejected**: ECE 9.27 pt
  against a null reference of 4.15, p < 0.001, bias +3.3 pt [−0.5 ; +6.7].
- In the segment (n = 47), the model predicts 36.9 % against 25.5 % observed (p = 0.035).
- The market beats the model on log loss: 0.3355 against 0.3657.

## Limits and status

- **No edge has been demonstrated.** The protocol needs 200 paper bets before any
  reading. Early-season calibration is rejected, and the market prices better than the
  model so far.
- The overround cannot be measured, because the market has one price only.
- The informational thesis (operators reprice slowly after a declared absence) is the
  remaining candidate. Pre-game minute reallocation after a declared absence is enabled
  in the NBA profile (`PREGAME_REALLOCATION`, adopted 04/10/2026). One reservation: it
  only adds minutes, and calibration over all players is rejected (bias −0.55 pt).
- The structural-thesis p-values come after extensive exploration of the same data set
  without pre-registration. They indicate a direction, not a proof.
- WNBA: Experiment 0 KILL. No edge thesis is written for that league.
- `storage` (odds scraper, closing-line capture) is not written.
- Status: NBA 2026-27 paper trading in progress. Updates are manual.

## Repository map

```
src/ddvalue/
  leagues/       league profiles (nba.py, wnba.py): rules, calibrated constants, frozen scope
  config.py      methodological thresholds, profile loading
  ingest/        box scores (nba_api), official injury reports (PDF)
  minutes/ possessions/ rates/ marginals/ joint/ recency.py   Block A
  pricing/       Block B: single-price value rule, devig (diagnostic only)
  analysis/      calibration tests, Experiment 0, paper-trading ledger, reference layer
  pipeline.py    end-to-end P(DD) for a slate
  journal.py     paper-bet journal with protocol checks
scripts/
  test_*.py      synthetic, known-truth test suites (no network, no database)
  run_all_checks.py   single entry point, binary verdict
  run_*.py       real-data runs and reports (need the local DuckDB)
  sweep_*.py     parameter sweeps (diagnostic)
sql/schema.sql   DuckDB schema
reports/<league>/  versioned reports behind each decision
docs/            state per league, decision log, pre-registration, method audit
```

The DuckDB database (`data/`) and all odds files are not part of this repository. The
database can be rebuilt with `scripts/run_ingest.py` (network access to the NBA stats
API required).

## Running the tests

Python 3.12. The test suites need no network and no database.

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # Windows; .venv/bin/pip elsewhere
PYTHONUTF8=1 python scripts/run_all_checks.py
PYTHONUTF8=1 DDVALUE_LEAGUE=wnba python scripts/run_all_checks.py
```

The exit code is 0 only if every suite passes.

## Note on language

The code comments and all documents in `docs/` are in **French**. `docs/DECISIONS.md` is
the dated decision log, `docs/ETAT_NBA.md` / `docs/ETAT_WNBA.md` give the current state,
and `docs/PRE_REGISTRATION_NBA.md` is the frozen protocol.

## Author

Alban Haton, data scientist, sports analytics, portfolio https://albanhtn.github.io
