"""ESPN fantasy scoring for offensive players (QB/RB/WR/TE), computed from nflverse stats.

Rules come from config/scoring/espn.yaml. Verified against ESPN's official points
(see `nflnn verify-scoring` and milestones.md, M3).
"""

from pathlib import Path

import polars as pl
import yaml

DEFAULT_CONFIG = Path("config/scoring/espn.yaml")

# (section, rule in espn.yaml) -> nflverse player_stats column
OFFENSE_COLUMNS: dict[tuple[str, str], str] = {
    ("passing", "yards"): "passing_yards",
    ("passing", "td"): "passing_tds",
    ("passing", "interception"): "passing_interceptions",
    ("passing", "two_point"): "passing_2pt_conversions",
    ("rushing", "yards"): "rushing_yards",
    ("rushing", "td"): "rushing_tds",
    ("rushing", "two_point"): "rushing_2pt_conversions",
    ("receiving", "reception"): "receptions",
    ("receiving", "yards"): "receiving_yards",
    ("receiving", "td"): "receiving_tds",
    ("receiving", "two_point"): "receiving_2pt_conversions",
    # Includes fumbles lost on kick/punt returns, which ESPN counts. The rushing_/
    # receiving_/sack_fumbles_lost columns miss those.
    ("misc", "fumble_lost"): "fumbles_lost_total",
    ("misc", "fumble_recovered_td"): "fumble_recovery_tds",
    # nflverse doesn't split kick vs. punt return TDs (see load_rules).
    ("misc", "kick_return_td"): "special_teams_tds",
}


def load_rules(path: Path = DEFAULT_CONFIG) -> dict[str, float]:
    """Return {nflverse column: points per unit}."""
    cfg = yaml.safe_load(Path(path).read_text())
    misc = cfg["misc"]
    if misc["kick_return_td"] != misc["punt_return_td"]:
        raise ValueError("kick and punt return TDs must score the same: nflverse combines them")
    return {col: float(cfg[section][rule]) for (section, rule), col in OFFENSE_COLUMNS.items()}


def points_expr(rules: dict[str, float]) -> pl.Expr:
    """Fantasy points for each row. Missing stats count as 0."""
    terms = [pl.col(col).fill_null(0).cast(pl.Float64) * pts for col, pts in rules.items()]
    return pl.sum_horizontal(terms).round(2).alias("fantasy_points")


def score_weeks(player_week: pl.DataFrame, rules: dict[str, float] | None = None) -> pl.DataFrame:
    """Add a `fantasy_points` column to weekly player stats."""
    return player_week.with_columns(points_expr(rules or load_rules()))


def score_seasons(scored_weeks: pl.DataFrame) -> pl.DataFrame:
    """Regular-season fantasy points per player-season (weeks 1-17/18, no playoffs)."""
    return (
        scored_weeks.filter(pl.col("season_type") == "REG")
        .group_by(["player_id", "season"])
        .agg(
            pl.col("fantasy_points").sum().round(2),
            pl.col("week").n_unique().alias("games"),
        )
        .sort(["season", "player_id"])
    )
