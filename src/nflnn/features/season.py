"""Per player-season tables built from weekly stats.

A "player-season" here is one player's regular season (no playoffs).
"""

from pathlib import Path

import polars as pl

from nflnn.ingest.teams import normalize_team_expr
from nflnn.scoring.espn import score_weeks

SKILL_POSITIONS = ["QB", "RB", "WR", "TE"]
# ESPN lists fullbacks/halfbacks as RBs.
POSITION_MAP = {"FB": "RB", "HB": "RB"}

# Stats summed over a season. Rates (per game, shares) are derived from these.
SEASON_SUMS = [
    "fantasy_points",
    "attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions",
    "carries", "rushing_yards", "rushing_tds",
    "targets", "receptions", "receiving_yards", "receiving_tds",
    "fumbles_lost_total",
]


def player_seasons(scored_weeks: pl.DataFrame) -> pl.DataFrame:
    """One row per (player_id, season): regular-season totals, games, position and main team."""
    reg = scored_weeks.filter(pl.col("season_type") == "REG").with_columns(
        pl.col("position").replace(POSITION_MAP)
    )
    main_team = (
        reg.group_by(["player_id", "season", "team"]).len()
        .sort(["len", "team"], descending=[True, False])
        .group_by(["player_id", "season"]).first()
        .select(["player_id", "season", "team"])
    )
    agg = reg.group_by(["player_id", "season"]).agg(
        pl.col("player_display_name").last().alias("name"),
        pl.col("position").drop_nulls().mode().first().alias("position"),
        pl.col("week").n_unique().alias("games"),
        *[pl.col(c).fill_null(0).sum().alias(c) for c in SEASON_SUMS],
    )
    return (
        agg.join(main_team, on=["player_id", "season"], how="left")
        .with_columns((pl.col("fantasy_points") / pl.col("games")).alias("ppg"))
        .sort(["season", "player_id"])
    )


def load_player_seasons(data_dir: Path) -> pl.DataFrame:
    weeks = pl.read_parquet(data_dir / "processed" / "player_week.parquet")
    return player_seasons(score_weeks(weeks))


def season_rosters(raw_dir: Path) -> pl.DataFrame:
    """(player_id, season, roster_team): every player on an NFL roster that season.

    roster_team is the team from the player's earliest roster entry that season,
    i.e. before any mid-season trade.
    """
    frames = []
    for f in sorted((raw_dir / "rosters").glob("*.parquet")):
        r = pl.read_parquet(f)
        # Older roster files (e.g. 1999) have no `week` column.
        week = pl.col("week").cast(pl.Int32) if "week" in r.columns else pl.lit(None, pl.Int32)
        frames.append(r.select(pl.col("season").cast(pl.Int32), "team", "gsis_id", week.alias("week")))
    return (
        pl.concat(frames)
        .drop_nulls("gsis_id")
        .sort(["season", "gsis_id", "week"])
        .group_by(["gsis_id", "season"]).first()
        .select(
            pl.col("gsis_id").alias("player_id"), "season",
            normalize_team_expr("team").alias("roster_team"),
        )
    )
