"""Baseline, metric and split tests."""

import numpy as np
import polars as pl
import pytest

from nflnn.models.baselines import last_year, weighted_3yr
from nflnn.models.evaluate import evaluate, rank_correlation
from nflnn.models.splits import fixed_split, rolling_splits


def test_weighted_3yr_skips_missing_seasons():
    df = pl.DataFrame({
        "fantasy_points_1": [100.0, None, None],
        "fantasy_points_2": [200.0, 60.0, None],
        "fantasy_points_3": [300.0, None, None],
    })
    pred = weighted_3yr(df, df, [])
    # (3*100 + 2*200 + 1*300) / 6 = 166.67 ; only year 2 -> 60 ; nothing -> 0
    assert pred == pytest.approx([1000 / 6, 60.0, 0.0])


def test_last_year_missing_is_zero():
    df = pl.DataFrame({"fantasy_points_1": [12.0, None]})
    assert list(last_year(df, df, [])) == [12.0, 0.0]


def scored(pred, actual, position="QB"):
    n = len(pred)
    return pl.DataFrame({"player_id": [str(i) for i in range(n)], "season": [2020] * n,
                         "position": [position] * n, "pred": pred, "actual": actual})


def test_perfect_order_gives_rank_1_and_zero_error():
    df = scored([10.0, 20.0, 30.0, 40.0], [10.0, 20.0, 30.0, 40.0])
    m = evaluate(df, teams=2)  # top 4 QBs
    assert m["mae"] == 0 and m["rmse"] == 0 and m["rank_QB"] == pytest.approx(1.0)


def test_rank_uses_union_of_top_predicted_and_top_actual():
    # teams=1 -> top 2 QBs. Top predicted = {0,1}, top actual = {2,3}: all 4 count.
    df = scored([40.0, 30.0, 20.0, 10.0], [10.0, 20.0, 30.0, 40.0])
    assert rank_correlation(df, teams=1)["QB"] == pytest.approx(-1.0)
    # Top predicted = {0,1}, top actual = {0,2}: only players 0,1,2 count.
    # pred ranks (3,2,1) vs actual ranks (3,1,2) -> Spearman 0.5. Players 3,4 are ignored.
    df2 = scored([40.0, 30.0, 1.0, 0.0, 2.0], [40.0, 1.0, 30.0, 25.0, 0.0])
    assert np.isclose(rank_correlation(df2, teams=1)["QB"], 0.5)


def test_rank_is_nan_when_too_few_players():
    df = scored([2.0, 1.0], [1.0, 2.0])
    assert np.isnan(rank_correlation(df, teams=1)["QB"])


def test_splits_never_train_on_or_after_predicted_seasons():
    val, test = fixed_split()
    assert val.train[1] < val.test[0] and test.train[1] < test.test[0]
    assert val.test == (2020, 2022) and test.test == (2023, 2025)
    for s in rolling_splits():
        assert s.train[1] == s.test[0] - 1
