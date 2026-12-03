"""Season-level usage and team-context tables (M5 features).

Usage = how much of the offense ran through a player when he played:
target share, carry share, air-yards share, WOPR, snap share.

Data gaps in nflverse (found 2026-12-02):
- Targets are missing (recorded as 0) for 2003-2008.
- Air yards are only reliable from 2009 on.
These are detected from the data and set to null rather than 0, so models see
"unknown", not "never targeted".
"""

from pathlib import Path

import polars as pl

from nflnn.ingest.teams import normalize_team_expr


def seasons_missing_targets(weeks: pl.DataFrame) -> list[int]:
    """Seasons where most player-weeks with catches show 0 targets (targets weren't recorded)."""
    reg = weeks.filter((pl.col("season_type") == "REG") & (pl.col("receptions") > 0))
    bad = (reg.group_by("season")
           .agg((pl.col("targets").fill_null(0) == 0).mean().alias("share"))
           .filter(pl.col("share") > 0.5))
    return sorted(bad["season"].to_list())


def seasons_missing_air_yards(weeks: pl.DataFrame) -> list[int]:
    """Seasons where air yards are mostly absent (< 50% of targeted player-weeks have any).

    In seasons with real air-yards data nearly every targeted player-week has some.
    """
    reg = weeks.filter((pl.col("season_type") == "REG") & (pl.col("targets").fill_null(0) > 0))
    have = (reg.group_by("season")
            .agg((pl.col("receiving_air_yards").fill_null(0) != 0).mean().alias("share")))
    seen = set(have["season"].to_list())
    all_seasons = weeks["season"].unique().to_list()
    bad = set(have.filter(pl.col("share") < 0.5)["season"].to_list()) | (set(all_seasons) - seen)
    return sorted(bad)


def player_usage(weeks: pl.DataFrame, team_weeks: pl.DataFrame, snaps: pl.DataFrame | None,
                 players: pl.DataFrame) -> pl.DataFrame:
    """Per (player_id, season): average shares over the regular-season games he played."""
    no_targets = seasons_missing_targets(weeks)
    no_air = seasons_missing_air_yards(weeks)
    team_carries = (team_weeks.filter(pl.col("season_type") == "REG")
                    .select("season", "week", normalize_team_expr("team").alias("team"),
                            pl.col("carries").alias("team_carries")))
    reg = (weeks.filter(pl.col("season_type") == "REG")
           .join(team_carries, on=["season", "week", "team"], how="left")
           .with_columns(
               pl.when(pl.col("team_carries") > 0)
               .then(pl.col("carries").fill_null(0) / pl.col("team_carries"))
               .alias("carry_share"),
           ))
    def clean(c: str) -> pl.Expr:
        # NaN / ±inf appear when a team total is 0 (e.g. sparse early air yards): treat as unknown.
        x = pl.col(c)
        return pl.when(x.is_finite()).then(x).otherwise(None)

    usage = reg.group_by(["player_id", "season"]).agg(
        clean("target_share").mean().alias("target_share"),
        clean("air_yards_share").mean().alias("air_yards_share"),
        clean("wopr").mean().alias("wopr"),
        pl.col("carry_share").mean(),
    ).with_columns(
        pl.when(pl.col("season").is_in(no_targets)).then(None).otherwise(pl.col("target_share"))
        .alias("target_share"),
        pl.when(pl.col("season").is_in(no_targets + no_air)).then(None)
        .otherwise(pl.col("air_yards_share")).alias("air_yards_share"),
        pl.when(pl.col("season").is_in(no_targets + no_air)).then(None)
        .otherwise(pl.col("wopr")).alias("wopr"),
    )
    if snaps is not None and snaps.height:
        pfr = players.select(pl.col("pfr_id"), pl.col("gsis_id").alias("player_id")).drop_nulls().unique("pfr_id")
        snap = (snaps.filter(pl.col("game_type") == "REG")
                .join(pfr, left_on="pfr_player_id", right_on="pfr_id")
                .group_by(["player_id", "season"])
                .agg(pl.col("offense_pct").mean().alias("snap_share")))
        usage = usage.join(snap, on=["player_id", "season"], how="left")
    else:
        usage = usage.with_columns(pl.lit(None, pl.Float64).alias("snap_share"))
    return usage


def team_context(team_weeks: pl.DataFrame, schedules: pl.DataFrame) -> pl.DataFrame:
    """Per (team, season): offensive volume and quality, per game, regular season."""
    reg = team_weeks.filter(pl.col("season_type") == "REG").with_columns(normalize_team_expr("team"))
    offense = reg.group_by(["team", "season"]).agg(
        pl.len().alias("g"),
        pl.col("attempts").sum(), pl.col("carries").sum(), pl.col("passing_yards").sum(),
        pl.col("rushing_yards").sum(), pl.col("sacks_suffered").sum(),
        pl.col("passing_epa").sum(), pl.col("passing_tds").sum(), pl.col("rushing_tds").sum(),
    ).select(
        "team", "season",
        (pl.col("attempts") / pl.col("g")).alias("team_pass_att_pg"),
        (pl.col("carries") / pl.col("g")).alias("team_rush_att_pg"),
        ((pl.col("passing_yards") + pl.col("rushing_yards")) / pl.col("g")).alias("team_yards_pg"),
        (pl.col("attempts") / (pl.col("attempts") + pl.col("carries"))).alias("team_pass_rate"),
        # QB/passing-game quality: expected points added per dropback.
        (pl.col("passing_epa") / (pl.col("attempts") + pl.col("sacks_suffered"))).alias("team_pass_epa"),
        ((pl.col("passing_tds") + pl.col("rushing_tds")) / pl.col("g")).alias("team_off_td_pg"),
    )
    games = schedules.filter(pl.col("game_type") == "REG").drop_nulls(["home_score", "away_score"])
    points = pl.concat([
        games.select("season", pl.col("home_team").alias("team"), pl.col("home_score").alias("pts")),
        games.select("season", pl.col("away_team").alias("team"), pl.col("away_score").alias("pts")),
    ]).with_columns(normalize_team_expr("team")).group_by(["team", "season"]).agg(
        pl.col("pts").mean().alias("team_points_pg"))
    return offense.join(points, on=["team", "season"], how="left")


def load_raw(raw_dir: Path, name: str) -> pl.DataFrame:
    files = sorted((raw_dir / name).glob("*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed") if files else pl.DataFrame()
