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

from nflnn.features.season import SKILL_POSITIONS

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
