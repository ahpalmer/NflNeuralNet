"""Scoring tests with hand-calculated examples. No network needed."""

import polars as pl
import pytest
import yaml

from nflnn.scoring.espn import load_rules, score_seasons, score_weeks
from nflnn.scoring.verify import compare, espn_points, name_key

RULES = load_rules()


def week(**stats) -> pl.DataFrame:
    """One player-week. Every stat the rules use defaults to 0, like a real nflverse row."""
    base = {"player_id": "00-0000001", "season": 2026, "week": 12, "season_type": "REG"}
    zeros = dict.fromkeys(RULES, 0)
    return pl.DataFrame([{**base, **zeros, **stats}])


def points(**stats) -> float:
    return score_weeks(week(**stats), RULES)["fantasy_points"][0]


# Real 2026 week 12 lines, checked against ESPN's official points.
def test_josh_allen_2026_week_12():
    assert points(passing_yards=81, passing_interceptions=2, rushing_yards=43) == 3.54


def test_james_cook_2026_week_12():
    assert points(rushing_yards=117, rushing_tds=1, receptions=1, receiving_yards=8) == 19.5


def test_zach_charbonnet_2026_week_12():
    assert points(rushing_yards=58, receptions=3, receiving_yards=12) == 10.0


def test_quarterback_line_with_every_passing_rule():
    # 300*0.04 + 3*4 - 2 + 2 (2-pt pass) + 20*0.1 - 2 (fumble lost) = 24
    assert points(passing_yards=300, passing_tds=3, passing_interceptions=1,
                  passing_2pt_conversions=1, rushing_yards=20, fumbles_lost_total=1) == 24.0


def test_two_point_conversions_and_rare_touchdowns():
    assert points(rushing_2pt_conversions=1, receiving_2pt_conversions=1) == 4.0
    assert points(special_teams_tds=1) == 6.0     # kick or punt return TD
    assert points(fumble_recovery_tds=1) == 6.0   # recovered own team's fumble in end zone


def test_return_fumbles_count_via_fumbles_lost_total():
    # A returner who loses a fumble on a kickoff: rushing/receiving_fumbles_lost are 0.
    assert points(rushing_fumbles_lost=0, receiving_fumbles_lost=0, fumbles_lost_total=1) == -2.0


def test_missing_stats_count_as_zero():
    assert points(passing_yards=None, rushing_yards=10) == 1.0


def test_negative_yards():
    assert points(rushing_yards=-2) == -0.2


def test_ppr_gives_a_point_per_catch():
    assert points(receptions=5) == 5.0


def test_kick_and_punt_return_tds_must_match(tmp_path):
    with open("config/scoring/espn.yaml") as fh:
        cfg = yaml.safe_load(fh)
    cfg["misc"]["punt_return_td"] = 4
    f = tmp_path / "s.yaml"
    f.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        load_rules(f)


def test_season_totals_use_regular_season_only():
    df = pl.concat([
        week(week=1, receptions=10),
        week(week=2, receptions=5),
        week(week=19, season_type="POST", receptions=8),
    ], how="diagonal")
    s = score_seasons(score_weeks(df, RULES))
    assert s["fantasy_points"].to_list() == [15.0]
    assert s["games"].to_list() == [2]


def espn_payload(players):
    return {"players": [{"player": {"id": pid, "fullName": name, "stats": [
        {"statSourceId": 0, "statSplitTypeId": 1, "scoringPeriodId": 5, "appliedTotal": pts},
        {"statSourceId": 1, "statSplitTypeId": 1, "scoringPeriodId": 5, "appliedTotal": 99.0},  # projection
    ]}} for pid, name, pts in players]}


def test_espn_points_reads_actuals_not_projections():
    df = espn_points(espn_payload([(1, "A Player", 12.5)]), 5)
    assert df["espn_points"].to_list() == [12.5]


def test_compare_matches_by_id_then_name():
    espn = espn_points(espn_payload([
        (1, "Id Match", 10.0),
        (2, "James Cook III", 19.5),   # not in crosswalk: matched by name
        (3, "Wrong Points", 5.0),
        (4, "Did Not Play", 0.0),      # not in nflverse, 0 points: ignored
        (5, "Missing Guy", 7.0),       # not in nflverse, has points: reported
    ]), 5)
    ours = pl.DataFrame({
        "player_id": ["00-1", "00-2", "00-3"],
        "player_display_name": ["Id Match", "James Cook", "Wrong Points"],
        "fantasy_points": [10.0, 19.5, 6.0],
    })
    ids = pl.DataFrame({"gsis_id": ["00-1", "00-3"], "espn_id": ["1", "3"]})
    c = compare("t", espn, ours, ids)
    assert c.compared == 3 and c.exact == 2
    assert c.mismatches == [("Wrong Points", 5.0, 6.0)]
    assert c.unmatched == [("Missing Guy", 7.0)]


def test_name_key_normalizes_suffixes_and_punctuation():
    assert name_key("James Cook III") == name_key("James Cook")
    assert name_key("D'Andre Swift") == name_key("DAndre Swift")
    assert name_key("Amon-Ra St. Brown") == "amonra st brown"


def test_missing_stat_column_is_an_error():
    # If nflverse ever renames a column, fail loudly instead of scoring it as 0.
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        score_weeks(week().drop("receptions"), RULES)
