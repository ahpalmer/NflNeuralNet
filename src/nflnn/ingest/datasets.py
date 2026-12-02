"""The nflverse datasets we download, and the first season each one has data for.

Coverage was checked on 2026-12-02 (see milestones.md, M0/M2).
"""

from collections.abc import Callable
from dataclasses import dataclass

import nflreadpy as nfl
import polars as pl

FIRST_SEASON = 1999  # first season with weekly player stats


@dataclass(frozen=True)
class Dataset:
    name: str
    # Per-season datasets take a season and return that season's rows.
    # Whole-table datasets (per_season=False) take no arguments.
    load: Callable[..., pl.DataFrame]
    per_season: bool = True
    first_season: int = FIRST_SEASON


DATASETS: list[Dataset] = [
    Dataset("player_stats", lambda s: nfl.load_player_stats(s, summary_level="week")),
    Dataset("team_stats", lambda s: nfl.load_team_stats(s, summary_level="week")),
    Dataset("rosters", nfl.load_rosters),
    Dataset("schedules", nfl.load_schedules),
    Dataset("snap_counts", nfl.load_snap_counts, first_season=2013),
    Dataset("injuries", nfl.load_injuries, first_season=2009),
    # Whole tables, not split by season.
    Dataset("draft_picks", nfl.load_draft_picks, per_season=False),
    Dataset("players", nfl.load_players, per_season=False),
    Dataset("ff_playerids", nfl.load_ff_playerids, per_season=False),
]


def current_season() -> int:
    return nfl.get_current_season()
