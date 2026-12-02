"""Combine raw player stats into one table and write a data-quality report."""

from pathlib import Path

import polars as pl

from nflnn.ingest.datasets import DATASETS
from nflnn.ingest.teams import normalize_team_expr


def load_seasons(raw_dir: Path, name: str) -> pl.DataFrame:
    files = sorted((raw_dir / name).glob("*.parquet"))
    if not files:
        return pl.DataFrame()
    # Column types differ slightly between seasons; "diagonal_relaxed" unifies them.
    return pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")


# Real NFL player IDs look like "00-0012345". nflverse also has placeholder rows:
# "Team" rows with no ID (plays credited to a team, e.g. aborted snaps) and IDs like "0".
VALID_PLAYER_ID = r"^\d{2}-\d{7}$"


def build_player_week(raw_dir: Path) -> tuple[pl.DataFrame, int]:
    """All seasons of weekly player stats, with relocated teams mapped to current codes.

    Returns (table, number of placeholder rows dropped).
    """
    df = load_seasons(raw_dir, "player_stats")
    if df.is_empty():
        return df, 0
    valid = df.filter(pl.col("player_id").str.contains(VALID_PLAYER_ID).fill_null(False))
    return valid.with_columns(
        normalize_team_expr("team").alias("team"),
        normalize_team_expr("opponent_team").alias("opponent_team"),
    ).sort(["season", "week", "player_id"]), df.height - valid.height


def expected_teams(season: int) -> int:
    # Browns returned in 1999 (31 teams); Texans joined in 2002 (32 teams).
    return 31 if season < 2002 else 32


def expected_reg_games(season: int) -> int:
    return 16 if season < 2021 else 17


def quality_report(
    raw_dir: Path, player_week: pl.DataFrame, current: int, dropped: int = 0
) -> tuple[str, list[str]]:
    """Return (markdown report, list of problems). Partial current season isn't a problem."""
    issues: list[str] = []
    lines = ["# Data quality report", ""]

    # Rows per season for every per-season dataset.
    counts: dict[str, dict[int, int]] = {}
    for ds in DATASETS:
        if ds.per_season:
            counts[ds.name] = {
                int(f.stem): pl.scan_parquet(f).select(pl.len()).collect().item()
                for f in (raw_dir / ds.name).glob("*.parquet")
            }
    seasons = sorted({s for c in counts.values() for s in c})
    lines += ["## Rows per season", ""]
    lines.append("| season | " + " | ".join(counts) + " |")
    lines.append("|---" * (len(counts) + 1) + "|")
    for s in seasons:
        cells = [str(counts[n].get(s, "—")) for n in counts]
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    for ds in DATASETS:
        if ds.per_season:
            for s in range(ds.first_season, (max(seasons) if seasons else ds.first_season) + 1):
                if s not in counts[ds.name]:
                    issues.append(f"{ds.name}: season {s} missing")
        elif not (raw_dir / f"{ds.name}.parquet").exists():
            issues.append(f"{ds.name}: file missing")

    if player_week.is_empty():
        issues.append("player_stats: no data")
        return "\n".join(lines), issues

    pw = player_week
    reg = pw.filter(pl.col("season_type") == "REG")

    # Per-season checks on player stats.
    lines += ["", "## Player stats by season (regular season)", ""]
    lines.append("| season | players | weeks | teams | max games/team |")
    lines.append("|---|---|---|---|---|")
    per = (
        reg.group_by("season")
        .agg(
            pl.col("player_id").n_unique().alias("players"),
            pl.col("week").n_unique().alias("weeks"),
            pl.col("team").drop_nulls().n_unique().alias("teams"),
        )
        .sort("season")
    )
    games = (
        reg.drop_nulls("team").select(["season", "team", "week"]).unique()
        .group_by(["season", "team"]).len()
        .group_by("season").agg(pl.col("len").max().alias("max_games"))
    )
    per = per.join(games, on="season").sort("season")
    for r in per.iter_rows(named=True):
        s = r["season"]
        lines.append(f"| {s} | {r['players']} | {r['weeks']} | {r['teams']} | {r['max_games']} |")
        if r["teams"] != expected_teams(s):
            issues.append(f"player_stats {s}: {r['teams']} teams, expected {expected_teams(s)}")
        if s < current and r["max_games"] != expected_reg_games(s):
            issues.append(
                f"player_stats {s}: max {r['max_games']} games/team, expected {expected_reg_games(s)}"
            )

    # Row-level checks.
    dups = pw.group_by(["player_id", "season", "week", "season_type"]).len().filter(pl.col("len") > 1)
    null_ids = pw.filter(pl.col("player_id").is_null()).height
    null_pos = pw.filter(pl.col("position").is_null()).height
    teams = sorted(pw["team"].drop_nulls().unique().to_list())
    lines += [
        "",
        "## Row checks (all seasons, regular + postseason)",
        "",
        f"- Rows: {pw.height:,}  |  players: {pw['player_id'].n_unique():,}",
        f"- Placeholder rows dropped (\"Team\" rows / fake IDs): {dropped}",
        f"- Duplicate player-weeks: {dups.height}",
        f"- Missing player_id: {null_ids}  |  missing position: {null_pos}",
        f"- Team codes after relocation mapping ({len(teams)}): {', '.join(teams)}",
    ]
    if dups.height:
        issues.append(f"player_stats: {dups.height} duplicate player-weeks")
    if null_ids:
        issues.append(f"player_stats: {null_ids} rows missing player_id")
    if len(teams) != 32:
        issues.append(f"player_stats: {len(teams)} distinct teams after mapping, expected 32")

    # Can every player be linked to the players table (birthdates, draft info)?
    players_file = raw_dir / "players.parquet"
    if players_file.exists():
        known = pl.read_parquet(players_file, columns=["gsis_id"])["gsis_id"]
        unknown = pw.filter(~pl.col("player_id").is_in(known.implode()))
        pts = unknown["fantasy_points_ppr"].sum() if "fantasy_points_ppr" in unknown.columns else 0
        n = unknown["player_id"].n_unique()
        lines.append(
            f"- Players not found in players table: {n} "
            f"({unknown.height} rows, {pts:.1f} PPR points total; can't be linked to bio/draft data)"
        )
        # A handful of obscure, unnamed players is expected. Many would mean a broken download.
        if n > 25:
            issues.append(f"players: {n} player_ids from player_stats not in players table")

    lines += ["", "## Problems", ""]
    lines += [f"- ⚠️ {i}" for i in issues] or ["- None"]
    lines += ["", f"_{current} is the current season, so it is partial._"]
    return "\n".join(lines) + "\n", issues
