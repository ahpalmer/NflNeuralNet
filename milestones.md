# NflNeuralNet — Milestones

A neural net that learns from 28 seasons of weekly NFL player data (1999–2026) to predict fantasy football points, rank players, and pick a fantasy team: a season-long draft first, weekly lineups later.

## How to use this file
- Each milestone has a **Goal**, a checklist, and a **Done when** line. Tick a box (`[x]`) when its task is finished.
- Work roughly in order: each milestone builds on the one before.
- Record decisions in the **Decisions log** at the bottom so we remember *why* we chose things.
- Put anything still unanswered in **Open questions**.

---

## What is a neural net? (plain English)
A neural net is a function with lots of adjustable knobs (called "weights"). You feed it numbers, such as a player's age and last season's yards, catches, and touchdowns, and it outputs a number, such as predicted fantasy points for next season.

**Training** means showing it thousands of historical examples where we already know the answer ("here's what we knew about this player before 2015, and here's what he actually scored in 2015"). After each example it nudges its knobs to shrink the error. After enough examples it picks up patterns: how age affects running backs, how a rookie season predicts a second season, and so on.

We then use it on the current season: predict every player's points, rank them, and draft the best team. The net itself is the "predict points" part. A separate, simpler piece of code (the draft picker) turns those predictions into roster choices.

We also build simple **baselines** (e.g. "just use last year's points"). If the neural net can't beat them, it isn't learning anything useful yet.

---

## Key decisions (summary)
| Topic | Decision |
|---|---|
| Language | **Python 3.12** |
| Environment | `uv` (dependencies + virtual env) |
| Data | **1999–2026 only** (seasons with weekly player stats). **nflverse** via `nflreadpy`: weekly player stats, rosters, schedules, snap counts (2012+), injuries (2009+). Free, CC BY 4.0. |
| Storage | Parquet files in `data/` (already git-ignored) |
| Tables | `polars` (or `pandas`) |
| Neural net | **PyTorch** |
| Baselines | `scikit-learn`, `lightgbm` |
| Tests | `pytest`, lint with `ruff` |
| Scoring | ESPN full PPR (confirmed in M0), stored in `config/scoring/espn.yaml` |
| First use case | Season-long draft rankings → then weekly lineups |

---

## M0 — Decisions & research
**Goal:** Pin down the rules before writing code.

- [x] Confirm ESPN's current default scoring. ✅ **Full PPR**, from ESPN's own league template ("FFL PPR Scoring") via their unofficial API. Full rules are in `config/scoring/espn.yaml`.
  - Offense: pass yd 0.04 (1 pt / 25 yds), pass TD 4, INT −2, rush/rec yd 0.1, rush/rec TD 6, reception 1, 2-pt conversion 2, fumble lost −2.
  - Kicker and D/ST rules recorded too (used in M10).
  - "PPR Fractional" in ESPN's docs means decimal yardage points, not half-PPR.
- [x] Confirm ESPN default roster slots and league size. ✅ Head-to-head points: QB, 2 RB, 2 WR, TE, FLEX (RB/WR/TE), D/ST, K, 7 bench, 1 IR (matches your league). ESPN defaults to 10 teams; **your league has 11**, set in config as `roster.teams`.
- [x] Confirm nflverse coverage for 1999–2026. ✅ Player stats, team stats, rosters, schedules: 1999+. Injuries: 2009+. Snap counts: **2013+** (2012 is empty). Draft picks: 1980+.
- [x] Decide on scope. ✅ QB/RB/WR/TE first; K and D/ST later (M10).

**ESPN API notes (unofficial, undocumented, may change):**
- Base: `https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{year}/segments/0/...`
- `leaguedefaults/1?view=mSettings` = Standard template, `leaguedefaults/3?view=mSettings` = PPR template. No login needed.
- A specific league: `leagueHistory/{id}` (2017 and earlier) or `seasons/{year}/segments/0/leagues/{id}` (2018+). Private leagues need the `espn_s2` and `SWID` browser cookies.
- Stat IDs and slot IDs are mapped to names by the `espn-api` Python package (github.com/cwendt94/espn-api). Candidate for M10 live-league integration.

**Done when:** scoring config and roster settings are written down in the Decisions log.

---

## M1 — Project setup (switch to Python)
**Goal:** A clean Python project that builds, tests, and lints.

- [x] Remove the .NET scaffold (`NflNeuralNet.sln`, `src/NflNeuralNet*`, `tests/NflNeuralNet.Core.Tests`) and the .NET entries in `.gitignore`.
- [x] `uv init`, create `pyproject.toml`, add dependencies.
- [x] Folder layout:
  ```
  src/nflnn/
    ingest/      # downloading + cleaning raw data
    scoring/     # fantasy point calculation
    features/    # building model inputs
    models/      # baselines + neural net
    draft/       # rankings, VORP, draft simulator, lineup optimizer
    cli.py
  config/scoring/espn.yaml
  data/raw/  data/processed/   (git-ignored)
  notebooks/
  tests/
  ```
- [x] Rewrite README (it currently says "predicting NFL game outcomes").
- [x] `pytest` and `ruff` run green on an empty test.

**Status:** ✅ Done 2026-12-02 (uv 0.13, Python 3.12, PyTorch 2.15).

**Done when:** `uv run pytest` passes and `uv run nflnn --help` prints usage.

---

## M2 — Data ingestion (1999–2026)
**Goal:** All historical weekly player data on disk in a consistent format.

We only use seasons with weekly player stats, which in nflverse means 1999 onward.

- [x] Weekly player stats → `data/raw/nflverse/player_stats/<season>.parquet`
- [x] Team stats (weekly), for team context in M5
- [x] Rosters (position, age/birthdate, team, draft info)
- [x] Schedules / game results
- [x] Snap counts (**2013+**, nflverse has none for 2012) and injuries (2009+). Missing years stay null, never 0.
- [x] Whole tables: draft picks, players (birthdates, college), ESPN/nflverse ID crosswalk (`ff_playerids`)
- [x] 2026 is in progress, so re-running ingestion refreshes the current season.
- [x] Team normalization: STL→LA Rams (2016), SD→LAC (2017), OAK→LV (2020). Applied in `data/processed/player_week.parquet`; raw files are kept as downloaded.
- [x] Data-quality report (`data/processed/quality_report.md`): rows per season, teams and games per season (31 teams 1999–2001, 16 games through 2020, 17 from 2021), duplicates, missing IDs, players that can't be linked.
- [x] Ingestion is idempotent (safe to re-run; skips past seasons already downloaded).
- [x] Placeholder rows dropped: nflverse "Team" rows with no player ID and fake IDs ("0", "XX-…"), ~21 per season, 6.7 PPR points across all 28 years.

**Status:** ✅ Done 2026-12-02. 147 files, 51 MB raw. `player_week.parquet`: 488,019 player-weeks, 11,687 players, 0 duplicates, 0 problems in the quality report. 4 obscure players (3.3 points total) can't be linked to the players table.

**Done when:** `nflnn ingest` produces 1999–2026 parquet files and the quality report shows no unexplained gaps.

---

## M3 — Fantasy scoring engine
**Goal:** Turn raw stats into ESPN fantasy points.

- [x] Load rules from `config/scoring/espn.yaml` (`src/nflnn/scoring/espn.py`).
- [x] Compute points per player-week (`score_weeks`) and per player-season (`score_seasons`, regular season only, no playoffs).
- [x] Unit tests with hand-calculated examples, including the real 2026 week 12 lines for Josh Allen, James Cook and Zach Charbonnet (`tests/test_scoring.py`).
- [x] Spot-check season totals: ESPN's top 25 players' season totals for 2024 and 2025 (49/50 exact; see below).
- [x] Use nflverse `fumbles_lost_total` for fumbles lost. It includes fumbles on kick/punt returns, which ESPN counts; adding up `rushing_`/`receiving_`/`sack_fumbles_lost` misses them.
- [x] Automated check against ESPN's official points: `uv run nflnn verify-scoring` scores **random weeks of 2024 and 2025** plus ESPN's top-25 season totals, and compares them with ESPN's `appliedTotal`. Players are matched by ESPN ID, then by name. ESPN responses are cached in `data/raw/espn/verify/`.
  - Passes at ≥ 99.5% exact matches with every ESPN scorer found. Rare differences are stat disagreements between the two sources, not scoring rules.
  - Run on 2026-12-02 (seed 7: 2024 weeks 5, 11, 13; 2025 weeks 2, 3, 4): **2,081/2,083 exact (99.90%)**. The two misses:
    - George Holani, 2025 week 2: nflverse credits a special-teams TD; ESPN's stats show kick returns but no TD (6-point difference).
    - Caleb Williams, 2025 week 6: rushing yards −2 (ESPN) vs +3 (nflverse), a 0.5-point difference in his season total.
  - Earlier run (random weeks 2024: 1, 6, 10; 2025: 5, 8, 17): 1,921/1,921 exact.
  - Note for the API: requests that set a `limit` must also include a sort, or ESPN returns HTTP 400.

**Status:** ✅ Done 2026-12-02.

**Done when:** tests pass and the spot-checks match within rounding.

---

## M4 — Exploration & baselines
**Goal:** Understand the data and set the bar the neural net has to beat.

- [x] Notebook `notebooks/01_exploration.ipynb`: points by position over the years, age curves, year-to-year consistency, who scores 0.
  - Top QBs have usually outscored every other position since ~2011; early 2000s were RB-dominated. TEs score far less.
  - Aging (same players year to year): RBs peak ~24 and decline fastest (−3.4 PPG by 30); WRs peak ~26; TEs ~25 and hold up better; QBs peak ~30.
  - Year-to-year correlation of season points is only ~0.6–0.7; QBs are the least predictable. Per-game rates are steadier than totals for RB/WR/TE.
- [x] Example table (`src/nflnn/features/build.py`): one row per player and target season N. Universe = QB/RB/WR/TE who played in one of N-1..N-3 and are on a roster in N; target = regular-season points in N (0 if they never play). ~550–650 players per season.
- [x] Baseline 1: "same as last year."
- [x] Baseline 2: weighted average of the last 3 seasons played (3/2/1).
- [x] Baseline 3: linear (ridge) regression.
- [x] Baseline 4: LightGBM.
- [x] Metrics (`src/nflnn/models/evaluate.py`): MAE/RMSE on season points, plus Spearman rank correlation per position among draft-relevant players (union of the top N by prediction and by actual; N = 2 QB, 4 RB, 5 WR, 2 TE per team × 11 teams).
- [x] `uv run nflnn baselines` writes `reports/baselines.md`.

**Results** (validation 2020–2022, trained on 2000–2019, M4 features: last 3 seasons' points/games/PPG, age, experience, position):

| model | MAE | RMSE | rank avg |
|---|---|---|---|
| last_year | **37.2** | 58.6 | 0.232 |
| weighted_3yr | 38.6 | 57.0 | 0.268 |
| linear | 39.0 | 53.8 | **0.287** |
| lightgbm | 37.8 | 53.5 | 0.259 |

Takeaway: with only past points, nothing beats "last year" by much, and ranking draft-relevant players is hard (rank ~0.23–0.29). M5's usage, team and rookie features are the next lever.

**Status:** ✅ Done 2026-12-02.

**Done when:** a results table compares all baselines on the validation seasons.

---

## M5 — Feature engineering (season-long)
**Goal:** One row per player-season holding only what was known *before* that season.

- [x] Prior 1–3 seasons: fantasy points, games played, points per game. Prior 1–2 seasons: per-game passing/rushing/receiving rates.
- [x] Player info: age (Sept 1), years in league, position, draft round/pick.
- [x] Usage (`src/nflnn/features/usage.py`), prior 1–2 seasons, averaged over games played: target share, carry share, air-yards share, WOPR, snap share (2013+).
- [ ] Red-zone usage: **deferred**. It isn't in the weekly player stats and would need play-by-play data.
- [x] Team context: the player's team at the start of season N, and that team's offense in N-1 (pass/rush attempts per game, yards per game, pass rate, passing EPA per dropback as a QB-quality proxy, TDs and points per game). `changed_team` flag.
- [x] Rookies: drafted QB/RB/WR/TE on a roster in their draft season (~75 per year) get rows with draft capital and team context; past stats are null. Undrafted rookies are left out.
- [x] Per-game rates, so 16- vs 17-game seasons compare fairly.
- [x] **No leakage:** tests change season N's stats and check that season N's features don't move (`tests/test_features.py`, `tests/test_features_full.py`).
- [x] **Data gaps found in nflverse:** targets aren't recorded for **2003–2008** (shown as 0), and air yards are only reliable from **2009**. Both are detected from the data and set to null (unknown) instead of 0. Fantasy points aren't affected.
- [x] Time-based splits (`src/nflnn/models/splits.py`). Training data is always *earlier* than the seasons being predicted:
  - **Train 2000–2019, validate 2020–2022, test 2023–2025** (target seasons; 1999 is history only). Test seasons are saved for one final check in M6.
  - **Rolling (walk-forward) validation:** train through Y-1 → predict Y, for Y = 2020…2025 (`uv run nflnn baselines --rolling`).
  - Splits are only for *measuring* the model. The final model is retrained on all of 1999–2025 (see M6).

**Results** (`reports/baselines.md`; same veterans for both feature sets, so this is the fair comparison):

| model | features | MAE (rolling) | rank avg (rolling) | rank avg (validation) |
|---|---|---|---|---|
| last_year | — | 36.5 | 0.233 | 0.232 |
| linear | M4 | 37.6 | 0.274 | 0.287 |
| linear | M5 | 36.1 | 0.290 | 0.297 |
| lightgbm | M4 | 36.3 | 0.259 | 0.259 |
| lightgbm | M5 | **34.5** | **0.301** | 0.296 |

M5 features help both models; LightGBM gains most (rank 0.259 → 0.301 rolling). Including rookies, LightGBM [full] has MAE 35.1 / rank 0.242 rolling. That's the number for the neural net to beat in M6.

**Status:** ✅ Done 2026-12-02 (red-zone usage deferred).

**Done when:** a feature table exists, has tests guarding against leakage, and the baselines are re-run on it with both the fixed and rolling splits.

---

## M6 — First neural net
**Goal:** A PyTorch model that predicts season fantasy points better than the baselines.

- [ ] Feed-forward network (multilayer perceptron): inputs → 2–3 hidden layers → 1 output (predicted points).
- [ ] Normalize inputs; handle missing values (nulls plus "is missing" flags).
- [ ] Training loop with validation, early stopping, and saved checkpoints.
- [ ] Plot training/validation loss curves.
- [ ] Tune the basics: layer sizes, learning rate, dropout.
- [ ] **Recency weighting experiment:** weight recent seasons more heavily in training. Keep it only if rolling validation improves.
- [ ] Compare against the M4 baselines on validation and rolling validation, then a single final check on the test seasons.
- [ ] **Final retrain:** take the chosen design and settings and retrain on **all of 1999–2025**, so the model learns from the most recent seasons too. This is the model used to predict 2026. The test score from the previous step is the estimate of how good it is.
- [ ] Write "what I learned" notes here.

**Done when:** the net beats the "last year" and linear baselines on validation and roughly matches or beats LightGBM, and a final model retrained on 1999–2025 is saved for 2026 predictions.

---

## M7 — Rankings & draft picker
**Goal:** Turn predictions into "who are the best players" and an actual drafted team.

- [ ] Predicted points → **value over replacement (VORP)** per position, so a QB and an RB can be compared fairly.
- [ ] Ranked big board (overall + by position).
- [ ] Snake-draft simulator (league size from `roster.teams` in config, currently 11; ESPN roster slots): our model drafts against simple opponents (best available / ADP-style).
- [ ] Sensitivity check: re-run rankings and the draft at 10, 11 and 12 teams to see how much league size moves things.
- [ ] Backtest 2023–2025: "If we'd drafted with this model, how many points would our team have scored, and where would it have finished?"

**Done when:** `nflnn rank --season 2026` and `nflnn draft --season 2025` (backtest) both work.

---

## M8 — Output / interface
**Goal:** Easy to run and easy to read.

- [ ] CLI: `nflnn ingest`, `nflnn train`, `nflnn rank --season YYYY`, `nflnn draft --season YYYY`.
- [ ] Export rankings to CSV and a simple HTML report.
- [ ] Save model versions with their validation scores.

**Done when:** a 2026 rankings report can be produced from scratch with the commands above.

---

## M9 — Weekly lineups
**Goal:** Predict weekly points and set the best starting lineup.

- [ ] Player-week features: recent form (last 3–5 games), opponent defense vs. position, home/away, bye weeks, injuries, snap share, Vegas lines/implied team totals (if a source is available).
- [ ] Weekly model (reuse M6 code; compare against baselines again).
- [ ] Lineup optimizer: best legal ESPN lineup from a given roster.
- [ ] Backtest start/sit decisions against actual results.

**Done when:** given a roster and a week, the tool recommends starters and beats a "start last week's starters" baseline.

---

## M10 — Stretch goals
- [ ] Kickers and D/ST.
- [ ] Uncertainty: floor/ceiling predictions, not just a single number.
- [ ] Sequence models (LSTM/transformer) over a player's whole career.
- [ ] Waiver-wire pickup suggestions.
- [ ] Connect to a live ESPN league (roster import).

---

## Decisions log
| Date | Decision | Why |
|---|---|---|
| 2026-12-02 | Use Python instead of C# | Standard language for ML; best libraries and tutorials. |
| 2026-12-02 | Data range 1999–2026 | Only seasons with weekly player stats; keeps one consistent data source (nflverse). |
| 2026-12-02 | ESPN full-PPR scoring and default roster, 11 teams (configurable) | Matches the app being used. Confirmed from ESPN's league template via their API (see M0 and `config/scoring/espn.yaml`). |
| 2026-12-02 | Season-long draft first, weekly later | Simpler data, and it directly answers "who are the best players." |
| 2026-12-02 | nflverse is the data source for 1999–2025; our scores are checked against ESPN's official points on random 2024–2025 weeks | nflverse has history back to 1999, ~150 stat columns (targets, air yards, snaps) and an open license. ESPN's API is unofficial and has fewer columns, but it's the official answer for fantasy points. Week 12 of 2026: the stats were identical in both. |
| 2026-12-02 | Treat nflverse targets 2003–2008 and air yards before 2009 as missing | They're recorded as 0 in nflverse even though players were targeted; null tells models "unknown" instead of "never targeted". |
| 2026-12-02 | Hold out recent seasons for testing, then retrain on 1999–2025 | Honest evaluation needs unseen later seasons; the final model still learns from the newest data. Rolling validation covers every recent season. |

## Open questions
- Is there a free historical ADP (average draft position) source for realistic draft-opponent simulation? (M7)
- Is there a free historical Vegas lines source for weekly features? (M9)
