"""Ingestion tests. These use fake loaders, so no network is needed."""

import polars as pl

from nflnn.ingest.datasets import Dataset
from nflnn.ingest.download import ingest
from nflnn.ingest.quality import build_player_week
from nflnn.ingest.teams import normalize_team


class FakeLoader:
    def __init__(self, fail_on: int | None = None):
        self.calls: list = []
        self.fail_on = fail_on

    def __call__(self, season=None):
        self.calls.append(season)
        if season == self.fail_on:
            raise ConnectionError("network down")
        return pl.DataFrame({"season": [season], "x": [1]})


def run(tmp_path, loader, **kw):
    ds = [Dataset("stats", loader, first_season=2000)]
    return ingest(2000, 2003, tmp_path, current=2003, datasets=ds, log=lambda _: None, **kw)


def test_downloads_every_season_into_its_own_file(tmp_path):
    loader = FakeLoader()
    run(tmp_path, loader)
    assert loader.calls == [2000, 2001, 2002, 2003]
    assert sorted(p.name for p in (tmp_path / "stats").iterdir()) == [
        "2000.parquet", "2001.parquet", "2002.parquet", "2003.parquet",
    ]


def test_rerun_skips_past_seasons_but_refreshes_current(tmp_path):
    run(tmp_path, FakeLoader())
    loader = FakeLoader()
    results = run(tmp_path, loader)
    assert loader.calls == [2003]
    assert [r.status for r in results] == ["skipped", "skipped", "skipped", "downloaded"]


def test_force_redownloads_everything(tmp_path):
    run(tmp_path, FakeLoader())
    loader = FakeLoader()
    run(tmp_path, loader, force=True)
    assert loader.calls == [2000, 2001, 2002, 2003]


def test_failure_is_reported_and_other_seasons_continue(tmp_path):
    results = run(tmp_path, FakeLoader(fail_on=2001))
    statuses = {r.season: r.status for r in results}
    assert statuses[2001].startswith("failed")
    assert statuses[2002] == "downloaded"
    assert not (tmp_path / "stats" / "2001.parquet").exists()


def test_seasons_before_first_season_are_not_requested(tmp_path):
    loader = FakeLoader()
    ds = [Dataset("snaps", loader, first_season=2002)]
    ingest(2000, 2003, tmp_path, current=2003, datasets=ds, log=lambda _: None)
    assert loader.calls == [2002, 2003]


def test_relocated_teams_map_to_current_codes():
    assert [normalize_team(t) for t in ["STL", "SD", "OAK", "LAR", "BUF", None]] == [
        "LA", "LAC", "LV", "LA", "BUF", None,
    ]


def test_build_player_week_combines_seasons_and_normalizes_teams(tmp_path):
    d = tmp_path / "player_stats"
    d.mkdir()
    pl.DataFrame({"player_id": ["00-0000001"], "season": [2001], "week": [1], "team": ["STL"],
                  "opponent_team": ["OAK"]}).write_parquet(d / "2001.parquet")
    # A later season with an extra column and a different integer type.
    pl.DataFrame({"player_id": ["00-0000001"], "season": [2020], "week": [1], "team": ["LA"],
                  "opponent_team": ["SD"], "new_col": [1.5]},
                 schema_overrides={"week": pl.Int64}).write_parquet(d / "2020.parquet")
    pw, dropped = build_player_week(tmp_path)
    assert dropped == 0
    assert pw["team"].to_list() == ["LA", "LA"]
    assert pw["opponent_team"].to_list() == ["LV", "LAC"]
    assert pw.height == 2 and "new_col" in pw.columns


def test_build_player_week_drops_placeholder_rows(tmp_path):
    d = tmp_path / "player_stats"
    d.mkdir()
    pl.DataFrame({"player_id": ["00-0012345", None, "0", "XX-0000001"], "season": [2001] * 4,
                  "week": [1] * 4, "team": ["BUF"] * 4, "opponent_team": ["MIA"] * 4},
                 ).write_parquet(d / "2001.parquet")
    pw, dropped = build_player_week(tmp_path)
    assert pw["player_id"].to_list() == ["00-0012345"]
    assert dropped == 3
