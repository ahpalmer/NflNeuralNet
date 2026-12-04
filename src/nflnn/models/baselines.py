"""Baselines the neural net has to beat.

1. last_year      - predict last season's points.
2. weighted_3yr   - weighted average of the last 3 seasons played (weights 3/2/1).
3. linear         - ridge regression on the features.
4. lightgbm       - gradient-boosted trees on the features.
"""

from collections.abc import Callable

import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nflnn.features.season import SKILL_POSITIONS

Model = Callable[[pl.DataFrame, pl.DataFrame, list[str]], np.ndarray]


def to_matrix(df: pl.DataFrame, features: list[str]) -> np.ndarray:
    """Numeric features (nulls -> NaN) plus one-hot position columns."""
    num = df.select([pl.col(c).cast(pl.Float64) for c in features]).to_numpy()
    pos = np.column_stack([(df["position"] == p).to_numpy().astype(float) for p in SKILL_POSITIONS])
    return np.hstack([num, pos])


def last_year(train: pl.DataFrame, test: pl.DataFrame, features: list[str]) -> np.ndarray:
    return test["fantasy_points_1"].fill_null(0.0).to_numpy()


def weighted_3yr(train: pl.DataFrame, test: pl.DataFrame, features: list[str]) -> np.ndarray:
    # Seasons the player didn't play are skipped, not counted as 0.
    pts = test.select([pl.col(f"fantasy_points_{k}") for k in (1, 2, 3)]).to_numpy().astype(float)
    w = np.array([3.0, 2.0, 1.0])
    mask = ~np.isnan(pts)
    num = np.nansum(pts * w, axis=1)
    den = (mask * w).sum(axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


def linear(train: pl.DataFrame, test: pl.DataFrame, features: list[str]) -> np.ndarray:
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=1.0),
    )
    model.fit(to_matrix(train, features), train["target_points"].to_numpy())
    return model.predict(to_matrix(test, features))


def lightgbm(train: pl.DataFrame, test: pl.DataFrame, features: list[str], seed: int = 0) -> np.ndarray:
    model = LGBMRegressor(
        n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1,
    )
    model.fit(to_matrix(train, features), train["target_points"].to_numpy())
    return model.predict(to_matrix(test, features))


BASELINES: dict[str, Model] = {
    "last_year": last_year,
    "weighted_3yr": weighted_3yr,
    "linear": linear,
    "lightgbm": lightgbm,
}
