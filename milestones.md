# NflNeuralNet — Milestones

Neural nets that learn from NFL data (1999–2026) to predict fantasy football points, rank players, and pick a fantasy team: a season-long draft first, weekly lineups later.

## The projects
One repository. They share the data download, ESPN scoring and feature code (`src/nflnn/ingest`, `scoring`, `features`).

| # | Name | Status | What it is | Milestones |
|---|---|---|---|---|
| 1 | **Gradebook** | 🟢 **Active** | The main pipeline. Phase 0: data, scoring, features. Phase 1: **three prediction nets**, each a different way to predict a player's season: Net 1 player net, Net 2 team-first net, Net 3 stacked net. Phase 2: **the drafter** ("who should I pick next?"), ending in a neural drafter trained by self-play. Phase 3: interface, weekly model and in-season moves. | M0–M11, D1–D6 |
| 2 | **All-22** | ⏸ Back burner | Learns from **player positions on the field** (overhead tracking of every player on every play) instead of box-score stats. Mostly a data-gathering project first. | A1–A5 |

Code layout: prediction nets in `src/nflnn/models/`, the drafter in `src/nflnn/draft/`, All-22 in `src/nflnn/all22/` when it starts.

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

# Project 1 — Gradebook (active)
Predicts every player's season from graded past seasons (supervised learning), then drafts a team.

# Phase 0 — Foundation: data, scoring, features

## M0 — Decisions & research
**Goal:** Pin down the rules before writing code.

- [x] Confirm ESPN's current default scoring. ✅ **Full PPR**, from ESPN's own league template ("FFL PPR Scoring") via their unofficial API. Full rules are in `config/scoring/espn.yaml`.
  - Offense: pass yd 0.04 (1 pt / 25 yds), pass TD 4, INT −2, rush/rec yd 0.1, rush/rec TD 6, reception 1, 2-pt conversion 2, fumble lost −2.
  - Kicker and D/ST rules recorded too (used in M5c).
  - "PPR Fractional" in ESPN's docs means decimal yardage points, not half-PPR.
- [x] Confirm ESPN default roster slots and league size. ✅ Head-to-head points: QB, 2 RB, 2 WR, TE, FLEX (RB/WR/TE), D/ST, K, 7 bench, 1 IR (matches your league). ESPN defaults to 10 teams; **your league has 11**, set in config as `roster.teams`.
- [x] Confirm nflverse coverage for 1999–2026. ✅ Player stats, team stats, rosters, schedules: 1999+. Injuries: 2009+. Snap counts: **2013+** (2012 is empty). Draft picks: 1980+.
- [x] Decide on scope. ✅ QB/RB/WR/TE first; K and D/ST added in M5c.

**ESPN API notes (unofficial, undocumented, may change):**
- Base: `https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{year}/segments/0/...`
- `leaguedefaults/1?view=mSettings` = Standard template, `leaguedefaults/3?view=mSettings` = PPR template. No login needed.
- A specific league: `leagueHistory/{id}` (2017 and earlier) or `seasons/{year}/segments/0/leagues/{id}` (2018+). Private leagues need the `espn_s2` and `SWID` browser cookies.
- Stat IDs and slot IDs are mapped to names by the `espn-api` Python package (github.com/cwendt94/espn-api). Candidate for live-league integration (M11) and downloading your league's drafts (D4).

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
- [ ] Red-zone usage: **deferred to M5b**. It isn't in the weekly player stats and needs play-by-play data.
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

## M5b — Team tendencies & team strength
**Goal:** Give the model a fuller picture of each player's *team*, not just the player. How a team plays decides who gets the points. Some teams run it in near the goal line, some throw it, and some have the QB sneak it. High-scoring offenses lift everyone on them. A bad defense can help too: the offense has to keep scoring, so it throws more and takes more chances.

M5 already adds a small amount of team context: the team's pass/rush volume, yards, passing EPA, TDs and points per game in N-1. This milestone adds much more and fills in the red-zone gap M5 deferred.

**Timing rule (no leakage):** a draft happens before the season, so features can only use team stats from **N-1 and earlier**. Using season N's own team stats would mean seeing the answer early. The weekly model (M10) can use season-to-date team stats instead.

- [ ] **Ingest play-by-play** (nflverse `load_pbp`, 1999+) into `data/raw/pbp/`. Red-zone, goal-line and game-situation stats need it.
- [ ] **Red-zone / goal-line tendencies** (team, per season):
  - Pass rate inside the 20, the 10 and the 5.
  - Share of red-zone TDs that were rushing vs. passing.
  - QB rushes inside the 5 as a share of goal-line runs (sneaks / "tush push").
  - Red-zone trips per game and TD rate per trip.
- [ ] **Player red-zone usage** (the item M5 deferred): share of the team's red-zone targets and carries, and of its carries inside the 5.
- [ ] **Offense strength and style:**
  - Points per game, yards per play, EPA per play, success rate.
  - Plays per game and pace (seconds per play).
  - Neutral-situation pass rate: score within 7 points, quarters 1–3. This shows what a team *wants* to do, without garbage time or protecting a lead skewing it.
- [ ] **Defense and game script:**
  - Points and EPA per play allowed.
  - Average combined points in the team's games (shootout tendency).
  - Share of plays run while trailing.
- [ ] **Change flags:** new head coach (from the schedules' coach columns). Starting QB changed: N-1's main passer isn't on the roster in N.
- [ ] **Smoothing:** besides N-1, add a 2-year average (N-1 and N-2) for the noisier team stats.
- [ ] **Combined features:** player share × team volume. Example: expected red-zone carries = player's red-zone carry share × team's red-zone carries per game.
- [ ] Join the features to every player on the team at the start of season N. This includes rookies and players who changed teams, who get their *new* team's numbers.
- [ ] Leakage tests like M5's: changing season N's play-by-play must not move season N's features.
- [ ] **Measure:** re-run LightGBM and linear with and without the M5b features on rolling validation. Keep the groups that help, report which team stats matter most (feature importance), and update the bar for M6.

**Done when:** the team features are in the example table, have leakage tests, and the baseline comparison shows whether they improve rolling validation.

---

## M5c — Kickers and D/ST
**Goal:** Cover all six ESPN roster positions, so the model and the draft picker handle **QB, RB, WR, TE, K and D/ST**. Every example gets **6 position flags** (one is 1, the rest 0).

A flag only helps if the training data has rows for that position, so this milestone adds kicker and D/ST examples, not just two more columns.

- [ ] **Scoring:** extend the M3 engine to K and D/ST using the rules already in `config/scoring/espn.yaml`. Extend `verify-scoring` to check them against ESPN's official points for random 2024–2025 weeks.
- [ ] **Data:**
  - Kickers: field goals made/missed by distance and extra points, from nflverse weekly player stats.
  - D/ST (scored as a team): sacks, interceptions, fumble recoveries, defensive and return TDs, safeties, blocked kicks, points allowed (schedules) and yards allowed.
- [ ] **Universe:**
  - Kickers: on a roster in N and kicked in one of N-1..N-3, plus drafted rookie kickers.
  - D/ST: all 32 teams every season, with relocations handled (`src/nflnn/ingest/teams.py`).
- [ ] **Features (seasons before N only):**
  - Kickers: **the team's offense is the main driver**, more than the kicker himself. A bad offense rarely reaches field-goal range; a great one scores TDs and leaves mostly extra points. Team features (from M5b and M5d): drives per game, how often drives reach field-goal range, how often those end in a TD vs. a field goal, points per game, and the projected starting QB. The kicker's own: accuracy by distance, leg range (long attempts), home stadium roof (dome/outdoor). The kicker's past points are less useful when he changes teams.
  - D/ST: last season's sacks, takeaways, points and yards allowed, defensive/return TDs. Last season's offenses of the teams on its schedule.
- [ ] **One shared table:** position-specific columns are empty (null, with "is missing" flags) for positions they don't apply to. For example, kickers have no target share and QBs have no field-goal accuracy.
- [ ] Metrics: add rank K and rank D/ST (top 11 each, one starter per team).
- [ ] Re-run the baselines with all six positions.
- [ ] Expectation to check (not a rule we code in): kicker and D/ST scoring swings a lot year to year, so rank scores will likely be low. If so, the model's predictions for them should bunch close together. Value over replacement (D1) is then small, so the draft picker takes them late on its own.

**Done when:** K and D/ST are scored and checked against ESPN, have rows and features in the example table with 6 position flags, and the baselines report results for all six positions.

---

## M5d — Teammates (who else is on the roster)
**Goal:** Predict each player knowing *who he plays with in season N*. Players share one offense: a WR's targets depend on the other receivers, an RB's carries on the other backs and on how often the team is ahead, and a QB's points on his receivers. Example: A.J. Brown left PHI for NE in 2026 (confirmed in our roster data). DeVonta Smith's 2026 row should know ~25% of the Eagles' targets just opened up, and Brown's row should know he now catches passes from a different QB.

What's already in M5: each player's own share last season (which reflects last season's competition), his team's offense last season, and a changed-team flag. What's missing: **who his teammates are this season**.

Uses only what's known at draft time: the roster at the start of season N (earliest-week roster, so in-season signings don't leak in) and everyone's stats from N-1 and earlier.

- [ ] **Vacated opportunity:** targets, carries, air yards and red-zone looks the team had in N-1 from players no longer on its roster ("up for grabs").
- [ ] **Competition:** the N-1 shares and points per game of the teammates still there and arriving, at the same position and overall. Arriving rookies count by draft capital.
- [ ] **Projected starting QB for season N:** the roster QB with the most N-1 starts, else the highest-drafted. His past stats (EPA per dropback, yards and TDs per game, rushing) become features for every receiver and back on that team. This replaces the team's N-1 passing numbers when the QB changed.
- [ ] **For QBs:** the quality of his pass catchers in N (their N-1 targets, yards per target, points per game) and of his RB.
- [ ] **For RBs:** receiver quality and how often the team played with a lead (game script from M5b): leading teams run more.
- [ ] **Share sanity check:** add up predicted target and carry shares per team. They can't plausibly total far over 100%; report the teams where they do.
- [ ] Leakage tests: changing season N's stats must not move season N's features.
- [ ] Measure with rolling validation as in M5b; keep what helps.

**Done when:** every example row carries its season-N teammate features, they're leak-tested, and rolling validation shows whether they help.

---

# Phase 1 — Prediction nets (three ways to predict a player's season)
All three predict the same thing (each player's season points) from the same example table (M5–M5d), so they can be compared fairly on the same validation seasons. Each must beat the M4/M5 baselines to count.

## M6 — Net 1: Player net (the basic one)
**Goal:** One row per player in, predicted season points out. The simplest neural net, and the bar for Nets 2 and 3.

**Step 0 — Build it by hand in NumPy first (learning step).** Same network as the PyTorch one (all features + 6 position flags → 64 → 32 → 1, ReLU), written from scratch in `src/nflnn/models/numpy_net.py`, so nothing is a black box:
- [ ] Forward pass: the matrix multiplies and ReLUs, ŷ = w₃ᵀ·ReLU(W₂·ReLU(W₁·x̃ + b₁) + b₂) + b₃.
- [ ] Loss: mean squared error.
- [ ] Backpropagation by hand: the chain-rule formulas for every weight's gradient.
- [ ] Gradient check: compare the hand-written gradients against numerical ones (nudge a weight by a tiny amount and measure how the loss changes). They should agree almost exactly.
- [ ] Weight update (plain gradient descent), mini-batches, a training loop over epochs, and a loss curve.
- [ ] Train it on the example table and score it on validation like the baselines.
- [ ] Cross-check: give the PyTorch version the same starting weights and one batch. The predictions and gradients should match the NumPy version.
- [ ] Notes here: what each piece does, and what surprised us.

Then the PyTorch version:

- [ ] Feed-forward network (multilayer perceptron): inputs → 2–3 hidden layers → 1 output (predicted points).
- [ ] Normalize inputs; handle missing values (nulls plus "is missing" flags).
- [ ] Training loop with validation, early stopping, and saved checkpoints.
- [ ] Plot training/validation loss curves.
- [ ] Tune the basics: layer sizes, learning rate, dropout.
- [ ] **Recency weighting experiment:** weight recent seasons more heavily in training. Keep it only if rolling validation improves.
- [ ] Compare against the baselines on validation and rolling validation.
- [ ] Write "what I learned" notes here.

**Done when:** the hand-built NumPy net trains, passes the gradient check and matches PyTorch, and the PyTorch net beats the "last year" and linear baselines on validation and roughly matches or beats LightGBM.

---

## M7 — Net 2: Team-first net (how the pros do it)
**Goal:** Predict the *team's* offense first, then split it among the players. A player's points = team volume × his share × his efficiency.

```
roster in N + team history ──► TEAM part ──► pass attempts, carries, red-zone trips, TDs per game
each player + teammates    ──► SHARE part ──► raw score per player ──softmax over teammates──► shares (sum to 100%)
each player's history      ──► EFFICIENCY part ──► yards per target/carry, catch rate, TD rate
points = volume × share × efficiency, then ESPN scoring
```

- [ ] **Team part (a small neural net):** predicts next season's team volume from last season's team stats *plus* the roster changes (projected QB, players lost and added, M5b/M5d). Last season's numbers are just arithmetic; the learned part is predicting *next* season after the roster changes. Compare it against "same as last year" and a linear model: with 32 teams × 26 seasons (~830 rows) a simple model may be just as good, and that's worth knowing.
- [ ] **Share part (a neural net with a softmax output):** one shared network scores each player on a team; a softmax across that team's players turns the scores into shares that add up to 100%. Like the digits net's 10 outputs, but one output per teammate. Separate shares for targets, carries and red-zone looks.
- [ ] **Efficiency part:** per-player yards per opportunity, catch rate, TD rate.
- [ ] **Trained together:** one combined error on what actually happened (each player's real points and stats, and the team's real totals); backpropagation updates all three parts at once.
- [ ] Advanced version: replace the share part with a transformer that looks at all teammates together (like AlphaStar reading its list of units).
- [ ] Compare with Net 1. In particular: RBs and WRs on weak offenses, and players changing teams.

**Done when:** Net 2 is trained jointly, its team totals and shares are sane, and it's compared with Net 1 on validation and rolling validation.

---

## M8 — Net 3: Stacked net, and choosing the final model
**Goal:** Combine the first two. Net 1's player predictions plus Net 2's team projections (team volume, the player's projected share, his team's projected points) become inputs to a second-stage net.

- [ ] **Honest inputs only:** the stage-1 predictions fed to Net 3 must come from models that didn't train on that season (walk-forward). A model's predictions on its own training seasons look better than they really are, and Net 3 would learn to trust them too much.
- [ ] Compare Nets 1, 2 and 3, and a simple average of them, on validation and rolling validation. Then one final check on the 2023–2025 test seasons.
- [ ] **Edge report (evaluation only):** on past seasons, compare our preseason predictions with ESPN's preseason projections. List where we disagreed most and who turned out right. ESPN's projections are never an input, only a scoreboard to find where we see something the app doesn't (e.g. good RBs on weak offenses).
- [ ] **Final retrain:** take the chosen model(s) and retrain on **all of 1999–2025**, so they learn from the most recent seasons too. This is what predicts 2026. The test score is the estimate of how good it is.

**Done when:** one model (or blend) is chosen, scored once on the test seasons, retrained on 1999–2025 and saved for 2026 predictions.

---

# Phase 2 — Drafter
**Goal:** Turn predictions into picks: "given the board, the draft order and everyone's rosters, who should I take next?" Built in steps, each tested against the last on real seasons it never saw.

**Leakage rule:** anything used to draft for season Y (predictions, simulated seasons, opponent models) may only come from data before Y.

## D1 — Rankings and a simple drafter
- [ ] Predicted points → **value over replacement (VORP)** per position, so a QB and an RB can be compared fairly.
- [ ] Ranked big board (overall + by position).
- [ ] Snake-draft engine: 11 teams (`roster.teams` in config), ESPN roster slots, any draft position.
- [ ] Simple drafter: best VORP available that fits the roster.
- [ ] Sensitivity check: 10, 11 and 12 teams.
- [ ] Backtest 2023–2025: how many points would our team have scored, and where would it have finished?

**Done when:** `nflnn rank --season 2026` and `nflnn draft --season 2025` (backtest) both work.

## D2 — Outcome ranges and a season simulator
- [ ] Each player gets a *range* of outcomes, not one number, built from real history: the walk-forward misses of the chosen model for similar players (position, age, injury history). No made-up "±30%" noise.
- [ ] Linked outcomes from Net 2's structure: draw each team's offense first, then how its players split it. Teammates boom or bust together; an injured player's share goes to his teammates.
- [ ] Honesty check on real seasons: about 80% of players land inside their 80% range.
- [ ] Simulate full seasons week by week (byes, injuries) and check they look like real ones.

**Done when:** simulated seasons pass the realism and range checks.

## D3 — Opponent model (how real people draft)
- [ ] Learn how humans pick from real draft data: ESPN's published average draft positions, plus the drafts from your own league (D4). Opinion data is fine *here*: it imitates the other managers, never feeds our predictions.
- [ ] Output: for a given board, how likely each available player is to be picked by a typical manager. This can be a small supervised net (a "human drafter" model).
- [ ] Not doing: scraping strangers' ESPN leagues by guessing league IDs (ESPN's terms, and other people's data). Aggregate ADP already summarizes millions of real ESPN drafts.

**Done when:** simulated opponents draft like real ESPN managers (checked against held-out real drafts).

## D4 — Replay your league's real drafts
- [ ] Download your league's past drafts from ESPN (draft results by pick; private leagues need your ESPN login cookies, stored locally and never committed). Find out how many seasons ESPN keeps.
- [ ] Replay each draft: your friends' real picks stand; at your picks, the drafter chooses instead.
- [ ] When the drafter takes a player a friend actually picked later, that friend picks a substitute: the opponent model's (D3) most likely choice from what's left. Every other real pick stands while the player is still available.
- [ ] Score with what actually happened that season, using the same lineup rule for every team (e.g. best possible lineup each week), so the draft is the only difference.
- [ ] Report: your real draft vs. each drafter, season by season.

**Done when:** every past draft of your league can be replayed with any drafter, with results.

## D5 — Look-ahead search
- [ ] At each pick, for each candidate player: simulate the rest of the draft (opponent model) and the season (D2) a few thousand times; take the candidate whose teams win most often.
- [ ] Handles "who won't be there at my next pick" and roster balance directly. No neural net needed; it's the bar for D6.

**Done when:** search beats the simple VORP drafter in simulation and in the D4 replays.

## D6 — Neural drafter
- [ ] A net that takes the draft state (available players and their ranges, my roster, other rosters, pick number, picks until my next turn) and outputs one score per available player. Take the highest.
- [ ] Train first by imitating the look-ahead search (supervised), then improve by self-play in a league of drafters on simulated seasons (reinforcement learning, AlphaStar-style: play against current and past versions).
- [ ] Expectation recorded up front: it may master simulated seasons and not real ones. The real tests are the D4 replays and walk-forward real seasons 2020–2025.

**Done when:** a report says whether the neural drafter beats search and VORP on real seasons.

---

# Phase 3 — Using it

## M9 — Output / interface
**Goal:** Easy to run and easy to read.

- [ ] CLI: `nflnn ingest`, `nflnn train`, `nflnn rank --season YYYY`, `nflnn draft --season YYYY`.
- [ ] Export rankings to CSV and a simple HTML report.
- [ ] Save model versions with their validation scores.
- [ ] Draft-day helper: enter picks as they happen; it suggests the next pick.

**Done when:** a 2026 rankings report can be produced from scratch with the commands above.

---

## M10 — Weekly model and in-season moves
**Goal:** Predict weekly points and manage the roster during the season.

- [ ] **Weekly net** (a second prediction net with different inputs): recent games (last 3–5), this season's usage so far, injury status, opponent defense vs. position, home/away, bye weeks. On-field facts only: no betting lines. Reuse Net 1/Net 2 code; compare against baselines again.
- [ ] Rest-of-season projections: sum of the weekly predictions for the remaining weeks.
- [ ] Start/sit and bench swaps: best legal ESPN lineup from a roster.
- [ ] Injury replacement: when a player is out, the best available replacement for those weeks.
- [ ] Waiver pickups: "pick up X, drop Y" when a free agent's rest-of-season projection beats your weakest player's.
- [ ] Backtest start/sit decisions against actual results.

**Done when:** given a roster and a week, the tool recommends starters and beats a "start last week's starters" baseline.

---

## M11 — Stretch goals
- [ ] Sequence models (LSTM/transformer) over a player's whole career.
- [ ] Connect to a live ESPN league (roster and free-agent import).

---

# Project 2 — All-22 (back burner)
**Idea:** Box scores say *what* happened (catches, yards). Player tracking says *how*: where all 22 players were, how open a receiver got, how much space a runner had. A net that sees that might predict future production better. The name comes from "All-22", the overhead coaches' film that shows every player.

**Main obstacle is data, not modeling.** What's known so far (to verify in A1):
- Real tracking exists only since about **2014–2016**. The NFL put RFID chips in players' shoulder pads, recording each player's position about 10 times a second ("Next Gen Stats"). **Nothing like it exists for 1999–2013.**
- The NFL doesn't publish its raw tracking. Public pieces:
  - **Big Data Bowl** (Kaggle, yearly since 2019): a few weeks or one season of real tracking per release. The competition rules may limit use to the competition, so check the license.
  - **nflverse** (already our source): weekly Next Gen Stats summaries (2016+: receiver separation, QB time to throw, etc.), per-play participation (who was on the field, formation; 2016+), and FTN charting (2022+).
- Building our own from **video** (computer vision to find each player in overhead film) is a large research project. All-22 film (NFL+) and broadcasts are licensed for watching, not for downloading or extracting data, so a legal check comes before any video work.
- Rule from Gradebook still applies: on-field facts only. Measured positions and charted events are facts. Some Next Gen Stats like "rush yards over expected" come from the NFL's own model; decide case by case.

## A1 — Data survey
- [ ] List every source of player-location data: years covered, size, license, cost.
- [ ] Confirm the Big Data Bowl terms of use.
- [ ] Decide which seasons are realistically possible (likely 2016+ partial, not all 26).

**Done when:** a short report says what data we can legally get and for which seasons.

## A2 — Video route (only if A1 says it's needed and allowed)
- [ ] Legal check: is any game film licensed for analysis?
- [ ] Feasibility test: detect players and map them to field coordinates for one game.

**Done when:** a go / no-go decision on building our own tracking data.

## A3 — Ingest and storage
- [ ] Download the chosen sources into `data/raw/` (tracking is large: millions of rows per season).
- [ ] Link tracking players to nflverse IDs.

**Done when:** the chosen data is stored and linked to existing player IDs.

## A4 — Tracking features into Gradebook
- [ ] Season-level features from tracking/NGS: average separation, routes run, alignment (slot vs. wide), yards after contact, etc.
- [ ] Add them to Gradebook's example table for the seasons that have them; measure whether rolling validation improves.

**Done when:** we know whether tracking features improve Gradebook.

## A5 — Play-level neural net
- [ ] A net that reads the 22 player positions on each play (e.g. a transformer over players) and predicts play outcomes; roll those up into fantasy points.
- [ ] Compare with Gradebook on the seasons where both exist.

**Done when:** a play-level model is trained and compared with Gradebook.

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
| 2026-12-03 | Add M5b (team tendencies & strength) before the neural net | A player's team shapes his points: red-zone run/pass habits, offensive strength, and defense that forces shootouts. Uses play-by-play; draft features only use seasons before N. |
| 2026-12-03 | Model inputs are on-field facts only: no Vegas lines, win totals, expert rankings or ADP | The model should learn from what happened on the field, not from other people's opinions. Opinion-based data might be revisited later as a separate experiment. |
| 2026-12-03 | Add K and D/ST to Gradebook (M5c): 6 position flags | The ESPN roster starts a K and a D/ST, so the model and draft picker need to rank them too. |
| 2026-12-03 | Add teammate features (M5d) and make team offense the main kicker input | Fantasy points are shared within an offense: who else is on the roster in season N changes each player's opportunity. Kicker scoring follows the offense more than the kicker. |
| 2026-12-03 | Split into three projects: Gradebook (active), Sim League and All-22 (back burner) | Compare three ways of learning: graded examples, self-play in simulated seasons, and player-tracking data. Gradebook first because the others depend on it or need data we don't have yet. |
| 2026-12-03 | Restructure Gradebook: three prediction nets (player, team-first, stacked), then a drafter phase that absorbs Sim League | The team and player models are intertwined; comparing three ways to predict shows which captures team effects best. The drafter (VORP → simulator → opponent model → replays of your league's drafts → search → neural drafter) needs the predictions first. |

## Open questions
- Is there a free historical ADP (average draft position) source for realistic draft-opponent simulation? (D3) Only used to imitate how the *other* drafters pick, never as an input to our model.
