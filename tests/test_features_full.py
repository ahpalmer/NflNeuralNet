"""Tests for the M5 feature set: rates, usage gaps, team context, rookies, leakage."""

import polars as pl

from nflnn.features.build import build_full_examples, with_rates
from nflnn.features.usage import seasons_missing_air_yards, seasons_missing_targets, team_context


def seasons_table():
    rows = []
    for pid, season, pts, team in [("a", 2010, 100.0, "BUF"), ("a", 2011, 160.0, "MIA"), ("a", 2012, 200.0, "MIA")]:
        rows.append({"player_id": pid, "season": season, "fantasy_points": pts, "games": 16, "ppg": pts / 16,
                     "position": "WR", "name": "A", "team": team, "attempts": 0, "passing_yards": 0,
                     "passing_tds": 0, "passing_interceptions": 0, "carries": 0, "rushing_yards": 0,
                     "rushing_tds": 0, "targets": 80, "receptions": 50, "receiving_yards": 640,
                     "receiving_tds": 4})
    return pl.DataFrame(rows)


SEASONS = seasons_table()
USAGE = pl.DataFrame({"player_id": ["a", "a"], "season": [2010, 2011], "target_share": [0.2, 0.25],
                      "carry_share": [0.0, 0.0], "air_yards_share": [0.3, 0.35], "wopr": [0.5, 0.6],
                      "snap_share": [None, 0.9]})
TEAM_CTX = pl.DataFrame({"team": ["MIA", "BUF", "MIA"], "season": [2011, 2011, 2012],
                         "team_pass_att_pg": [35.0, 30.0, 99.0], "team_rush_att_pg": [25.0, 28.0, 99.0],
                         "team_yards_pg": [350.0, 320.0, 999.0], "team_pass_rate": [0.58, 0.52, 0.9],
                         "team_pass_epa": [0.1, 0.0, 9.0], "team_off_td_pg": [2.5, 2.0, 9.0],
                         "team_points_pg": [24.0, 20.0, 99.0]})
ROSTERS = pl.DataFrame({"player_id": ["a", "r"], "season": [2012, 2012], "roster_team": ["MIA", "BUF"]})
PLAYERS = pl.DataFrame({
    "gsis_id": ["a", "r", "u"], "birth_date": ["1988-01-01", "1990-01-01", "1990-01-01"],
    "rookie_season": [2010, 2012, 2012], "draft_year": [2010, 2012, 2012], "draft_round": [2, 1, None],
    "draft_pick": [40, 12, None], "position": ["WR", "HB", "WR"], "display_name": ["A", "Rookie R", "U"],
})


def build(seasons=SEASONS):
    return build_full_examples(seasons, USAGE, TEAM_CTX, ROSTERS, PLAYERS, [2012], missing_target_seasons=[])


def test_full_examples_lags_usage_team_context_and_draft():
    a = build().filter(pl.col("player_id") == "a").row(0, named=True)
    assert a["receiving_yards_pg_1"] == 40.0          # 2011: 640 / 16
    assert a["target_share_1"] == 0.25 and a["target_share_2"] == 0.2
    assert a["snap_share_2"] is None                  # 2010: no snap data
    assert a["team_pass_att_pg_1"] == 35.0            # 2012 team MIA, its 2011 numbers (not 2012's 99)
    assert a["changed_team"] == 0                     # MIA in 2011 and 2012
    assert (a["draft_round"], a["draft_pick"], a["is_rookie"]) == (2, 40, 0)
    assert a["target_points"] == 200.0


def test_drafted_rookies_are_included_undrafted_are_not():
    ex = build()
    r = ex.filter(pl.col("player_id") == "r").row(0, named=True)
    assert r["is_rookie"] == 1 and r["position"] == "RB"     # HB maps to RB
    assert r["fantasy_points_1"] is None and r["draft_pick"] == 12
    assert r["name"] == "Rookie R" and r["target_points"] == 0.0
    assert r["team_pass_att_pg_1"] == 30.0                   # BUF's 2011 offense
    assert "u" not in ex["player_id"].to_list()              # undrafted, not on a roster


def test_full_features_ignore_target_season_stats():
    changed = SEASONS.with_columns(
        pl.when(pl.col("season") == 2012).then(pl.lit(9999)).otherwise(pl.col(c)).alias(c)
        for c in ["fantasy_points", "receiving_yards", "targets", "games"])
    ex1, ex2 = build(), build(changed)
    feats = [c for c in ex1.columns if not c.startswith("target_")]
    assert ex1.select(feats).equals(ex2.select(feats))


def test_target_rates_are_null_in_seasons_without_target_data():
    out = with_rates(SEASONS, missing_target_seasons=[2010])
    assert out.filter(pl.col("season") == 2010)["targets_pg"][0] is None
    assert out.filter(pl.col("season") == 2011)["targets_pg"][0] == 5.0


def weeks(season, receptions, targets, air):
    return pl.DataFrame({"season": [season] * 4, "season_type": ["REG"] * 4,
                         "receptions": receptions, "targets": targets, "receiving_air_yards": air})


def test_detects_seasons_without_targets_or_air_yards():
    w = pl.concat([
        weeks(2004, [3, 2, 5, 1], [0, 0, 0, 0], [0, 0, 0, 0]),      # no targets recorded
        weeks(2000, [3, 2, 5, 1], [4, 3, 6, 2], [0, 0, 0, 12]),     # targets, sparse air yards
        weeks(2015, [3, 2, 5, 1], [4, 3, 6, 2], [30, -2, 55, 12]),  # full data
    ])
    assert seasons_missing_targets(w) == [2004]
    assert seasons_missing_air_yards(w) == [2000, 2004]


def test_team_context_per_game_and_points():
    tw = pl.DataFrame({"season": [2020, 2020], "week": [1, 2], "season_type": ["REG", "REG"],
                       "team": ["OAK", "OAK"], "attempts": [30, 40], "carries": [20, 30],
                       "passing_yards": [200, 300], "rushing_yards": [100, 100], "sacks_suffered": [2, 2],
                       "passing_epa": [3.2, 4.0], "passing_tds": [2, 1], "rushing_tds": [1, 0]})
    sched = pl.DataFrame({"season": [2020, 2020], "game_type": ["REG", "REG"], "home_team": ["OAK", "KC"],
                          "away_team": ["KC", "OAK"], "home_score": [24, 30], "away_score": [20, 10]})
    r = team_context(tw, sched).row(0, named=True)
    assert r["team"] == "LV"                                   # relocation applied
    assert r["team_pass_att_pg"] == 35.0 and r["team_rush_att_pg"] == 25.0
    assert r["team_pass_epa"] == 7.2 / 74
    assert r["team_points_pg"] == 17.0                         # (24 + 10) / 2
