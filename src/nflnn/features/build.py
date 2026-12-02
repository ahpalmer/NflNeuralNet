"""Build model examples: one row per (player, target season N).

Every feature uses only information available *before* season N:
stats from seasons N-1, N-2, N-3 and facts known at draft time (age, position).
The target is the player's regular-season fantasy points in season N.

Who gets a row for season N (the "universe"):
- QB/RB/WR/TE who played in at least one of seasons N-1..N-3, and
- are on an NFL roster in season N (retired players are known before a draft).
A player on a roster who never plays in N gets a target of 0, so injuries and
lost jobs count against predictions, as they would in a real draft.

Known, accepted leak: nflverse's season roster also lists players signed during
season N. They're few and mostly score little.
"""

import polars as pl

from nflnn.features.season import POSITION_MAP, SKILL_POSITIONS

LAGS = (1, 2, 3)
# Season columns turned into lag features (M4 baseline set).
BASE_LAG_COLUMNS = ["fantasy_points", "games", "ppg"]


def add_lags(base: pl.DataFrame, seasons: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """For each column c, add c_1, c_2, c_3 = value in seasons N-1, N-2, N-3 (null if absent)."""
    for k in LAGS:
        lag = seasons.select(
            "player_id",
            (pl.col("season") + k).alias("season"),
            *[pl.col(c).alias(f"{c}_{k}") for c in columns],
        )
        base = base.join(lag, on=["player_id", "season"], how="left")
    return base


def universe(seasons: pl.DataFrame, rosters: pl.DataFrame, target_seasons: list[int]) -> pl.DataFrame:
    """(player_id, season, position) rows for players we predict in each target season."""
    played = seasons.filter(pl.col("games") > 0).select("player_id", "season", "position")
    rows = []
    for k in LAGS:
        rows.append(played.with_columns(pl.col("season") + k, pl.lit(k).alias("lag")))
    candidates = (
        pl.concat(rows)
        .filter(pl.col("season").is_in(target_seasons))
        # Position as of the most recent season played.
        .sort("lag")
        .group_by(["player_id", "season"]).first()
        .filter(pl.col("position").is_in(SKILL_POSITIONS))
        .select("player_id", "season", "position")
    )
    on_roster = rosters.select("player_id", "season").unique()
    return candidates.join(on_roster, on=["player_id", "season"], how="semi")


def add_bio(df: pl.DataFrame, players: pl.DataFrame, seasons: pl.DataFrame) -> pl.DataFrame:
    """Age on Sept 1 of the target season, and years since the player's first NFL season."""
    first_seen = seasons.group_by("player_id").agg(pl.col("season").min().alias("first_stat_season"))
    bio = players.select(
        pl.col("gsis_id").alias("player_id"),
        pl.col("birth_date").str.to_date(strict=False).alias("birth_date"),
        pl.col("rookie_season"),
    ).unique("player_id")
    out = df.join(bio, on="player_id", how="left").join(first_seen, on="player_id", how="left")
    season_start = pl.date(pl.col("season"), 9, 1)
    return out.with_columns(
        ((season_start - pl.col("birth_date")).dt.total_days() / 365.25).round(2).alias("age"),
        (pl.col("season") - pl.min_horizontal("rookie_season", "first_stat_season")).alias("years_exp"),
    ).drop("birth_date", "rookie_season", "first_stat_season")


def add_target(df: pl.DataFrame, seasons: pl.DataFrame) -> pl.DataFrame:
    target = seasons.select(
        "player_id", "season",
        pl.col("fantasy_points").alias("target_points"),
        pl.col("games").alias("target_games"),
        pl.col("name").alias("target_name"),
    )
    return df.join(target, on=["player_id", "season"], how="left").with_columns(
        pl.col("target_points").fill_null(0.0),
        pl.col("target_games").fill_null(0),
    )


def add_names(df: pl.DataFrame, seasons: pl.DataFrame) -> pl.DataFrame:
    names = seasons.sort("season").group_by("player_id").agg(pl.col("name").last())
    return df.join(names, on="player_id", how="left")


def build_base_examples(
    seasons: pl.DataFrame,
    rosters: pl.DataFrame,
    players: pl.DataFrame,
    target_seasons: list[int],
) -> pl.DataFrame:
    """M4 example table: universe + lagged points/games/ppg + age + experience + target."""
    df = universe(seasons, rosters, target_seasons)
    df = add_lags(df, seasons, BASE_LAG_COLUMNS)
    df = add_bio(df, players, seasons)
    df = add_names(df, seasons)
    df = add_target(df, seasons).drop("target_name")
    return df.sort(["season", "player_id"])


BASE_FEATURES = [f"{c}_{k}" for c in BASE_LAG_COLUMNS for k in LAGS] + ["age", "years_exp"]


# ---------------------------------------------------------------------------
# M5: full feature set
# ---------------------------------------------------------------------------

RATE_STATS = [
    "attempts", "passing_yards", "passing_tds", "passing_interceptions",
    "carries", "rushing_yards", "rushing_tds",
    "targets", "receptions", "receiving_yards", "receiving_tds",
]
USAGE_COLUMNS = ["target_share", "carry_share", "air_yards_share", "wopr", "snap_share"]
TEAM_COLUMNS = ["team_pass_att_pg", "team_rush_att_pg", "team_yards_pg", "team_pass_rate",
                "team_pass_epa", "team_off_td_pg", "team_points_pg"]
RATE_LAGS = (1, 2)


def with_rates(seasons: pl.DataFrame, missing_target_seasons: list[int]) -> pl.DataFrame:
    """Add per-game rates (<stat>_pg). Targets are null in seasons where they weren't recorded."""
    rates = []
    for c in RATE_STATS:
        rate = pl.col(c) / pl.col("games")
        if c == "targets":
            rate = pl.when(pl.col("season").is_in(missing_target_seasons)).then(None).otherwise(rate)
        rates.append(rate.alias(f"{c}_pg"))
    return seasons.with_columns(rates)


def rookie_universe(players: pl.DataFrame, rosters: pl.DataFrame, target_seasons: list[int]) -> pl.DataFrame:
    """Drafted QB/RB/WR/TE rookies on a roster in their draft season."""
    rookies = players.select(
        pl.col("gsis_id").alias("player_id"),
        pl.col("draft_year").alias("season"),
        pl.col("position").replace(POSITION_MAP).alias("position"),
        "draft_round",
    ).filter(
        pl.col("draft_round").is_not_null()
        & pl.col("season").is_in(target_seasons)
        & pl.col("position").is_in(SKILL_POSITIONS)
    ).drop("draft_round").unique(["player_id", "season"])
    on_roster = rosters.select("player_id", "season").unique()
    return rookies.join(on_roster, on=["player_id", "season"], how="semi")


def build_full_examples(
    seasons: pl.DataFrame,
    usage: pl.DataFrame,
    team_ctx: pl.DataFrame,
    rosters: pl.DataFrame,
    players: pl.DataFrame,
    target_seasons: list[int],
    missing_target_seasons: list[int],
) -> pl.DataFrame:
    """M5 example table: M4 features + per-game rates, usage, team context, draft capital, rookies."""
    veterans = universe(seasons, rosters, target_seasons)
    rookies = rookie_universe(players, rosters, target_seasons).join(
        veterans, on=["player_id", "season"], how="anti")
    df = pl.concat([veterans, rookies.select(veterans.columns)])

    rated = with_rates(seasons, missing_target_seasons).join(usage, on=["player_id", "season"], how="left")
    df = add_lags(df, rated, BASE_LAG_COLUMNS)
    for k in RATE_LAGS:
        lag = rated.select(
            "player_id", (pl.col("season") + k).alias("season"),
            *[pl.col(f"{c}_pg").alias(f"{c}_pg_{k}") for c in RATE_STATS],
            *[pl.col(c).alias(f"{c}_{k}") for c in USAGE_COLUMNS],
        )
        df = df.join(lag, on=["player_id", "season"], how="left")

    # Team the player is on at the start of season N, and that team's offense in N-1.
    df = df.join(rosters, on=["player_id", "season"], how="left")
    prev_team = seasons.select("player_id", (pl.col("season") + 1).alias("season"), pl.col("team").alias("team_1"))
    df = df.join(prev_team, on=["player_id", "season"], how="left")
    ctx = team_ctx.select(
        pl.col("team").alias("roster_team"), (pl.col("season") + 1).alias("season"),
        *[pl.col(c).alias(f"{c}_1") for c in TEAM_COLUMNS],
    )
    df = df.join(ctx, on=["roster_team", "season"], how="left").with_columns(
        pl.when(pl.col("team_1").is_null() | pl.col("roster_team").is_null()).then(None)
        .otherwise((pl.col("roster_team") != pl.col("team_1")).cast(pl.Int8)).alias("changed_team"),
    )

    draft = players.select(pl.col("gsis_id").alias("player_id"), "draft_round", "draft_pick").unique("player_id")
    df = df.join(draft, on="player_id", how="left")
    df = add_bio(df, players, seasons).with_columns(
        (pl.col("years_exp").fill_null(0) == 0).cast(pl.Int8).alias("is_rookie"))
    df = add_names(df, seasons)
    # Rookies have no stats yet: take their name from the players table.
    names = players.select(pl.col("gsis_id").alias("player_id"), pl.col("display_name")).unique("player_id")
    df = df.join(names, on="player_id", how="left").with_columns(
        pl.coalesce("name", "display_name").alias("name")).drop("display_name")
    df = add_target(df, seasons).drop("target_name")
    return df.sort(["season", "player_id"])


FULL_FEATURES = (
    BASE_FEATURES
    + [f"{c}_pg_{k}" for k in RATE_LAGS for c in RATE_STATS]
    + [f"{c}_{k}" for k in RATE_LAGS for c in USAGE_COLUMNS]
    + [f"{c}_1" for c in TEAM_COLUMNS]
    + ["changed_team", "draft_round", "draft_pick", "is_rookie"]
)
