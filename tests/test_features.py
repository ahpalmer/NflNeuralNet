"""Feature-building tests on small hand-made tables."""

import polars as pl

from nflnn.features.build import add_lags, build_base_examples, universe
from nflnn.features.season import player_seasons


def season_row(pid, season, pts, games=16, pos="WR", name=None):
    return {"player_id": pid, "season": season, "fantasy_points": float(pts), "games": games,
            "ppg": pts / games if games else None, "position": pos, "name": name or pid}


SEASONS = pl.DataFrame([
    season_row("a", 2010, 100), season_row("a", 2011, 150), season_row("a", 2012, 200),
    season_row("b", 2009, 80, pos="RB"),            # last played 2009
    season_row("k", 2011, 120, pos="K"),            # kicker: not a skill position
    season_row("c", 2011, 50),                      # played 2011, not on a 2012 roster (retired)
])
ROSTERS = pl.DataFrame({"player_id": ["a", "b", "k", "a"], "season": [2012, 2012, 2012, 2013]})
PLAYERS = pl.DataFrame({"gsis_id": ["a", "b"], "birth_date": ["1990-09-01", "1985-03-01"],
                        "rookie_season": [2010, 2008]})


def test_universe_needs_recent_play_skill_position_and_roster():
    u = universe(SEASONS, ROSTERS, [2012])
    # a: played 2011, on roster. b: played 2009 (3 seasons back), on roster.
    # k: kicker. c: not on a 2012 roster.
    assert sorted(u["player_id"]) == ["a", "b"]


def test_universe_drops_players_whose_last_game_was_over_3_seasons_ago():
    rosters = pl.DataFrame({"player_id": ["b"], "season": [2013]})
    assert universe(SEASONS, rosters, [2013]).height == 0  # b last played 2009


def test_lags_come_from_earlier_seasons_only():
    base = pl.DataFrame({"player_id": ["a"], "season": [2012]})
    out = add_lags(base, SEASONS, ["fantasy_points"])
    assert out.select("fantasy_points_1", "fantasy_points_2", "fantasy_points_3").row(0) == (150.0, 100.0, None)


def test_examples_target_age_and_experience():
    ex = build_base_examples(SEASONS, ROSTERS, PLAYERS, [2012, 2013])
    a12 = ex.filter((pl.col("player_id") == "a") & (pl.col("season") == 2012)).row(0, named=True)
    assert a12["target_points"] == 200.0          # 2012 actual
    assert a12["fantasy_points_1"] == 150.0       # 2011 (never 2012)
    assert a12["age"] == 22.0
    assert a12["years_exp"] == 2
    b12 = ex.filter(pl.col("player_id") == "b").row(0, named=True)
    assert b12["target_points"] == 0.0 and b12["target_games"] == 0   # on roster, never played


def test_changing_the_target_season_does_not_change_its_features():
    """Leakage guard: features for season N must not depend on season N's stats."""
    ex1 = build_base_examples(SEASONS, ROSTERS, PLAYERS, [2012])
    changed = SEASONS.with_columns(
        pl.when(pl.col("season") == 2012).then(9999.0).otherwise(pl.col("fantasy_points")).alias("fantasy_points"))
    ex2 = build_base_examples(changed, ROSTERS, PLAYERS, [2012])
    feats = [c for c in ex1.columns if not c.startswith("target")]
    assert ex1.select(feats).equals(ex2.select(feats))
    assert ex2.filter(pl.col("player_id") == "a")["target_points"][0] == 9999.0


def test_player_seasons_uses_regular_season_and_maps_fullbacks():
    weeks = pl.DataFrame({
        "player_id": ["x"] * 3, "player_display_name": ["X"] * 3, "season": [2020] * 3,
        "week": [1, 2, 19], "season_type": ["REG", "REG", "POST"], "position": ["FB"] * 3,
        "team": ["BUF"] * 3, "fantasy_points": [10.0, 5.0, 30.0],
    }).with_columns([pl.lit(0).alias(c) for c in [
        "attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions",
        "carries", "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards",
        "receiving_tds", "fumbles_lost_total"]])
    s = player_seasons(weeks).row(0, named=True)
    assert (s["fantasy_points"], s["games"], s["ppg"], s["position"]) == (15.0, 2, 7.5, "RB")
