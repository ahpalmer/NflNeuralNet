"""How good is a set of season-long predictions?

- MAE / RMSE: average size of the miss, in fantasy points.
- Rank correlation (Spearman): for drafting, the *order* of players matters more
  than the exact number. Measured per position among the players that matter in an
  11-team league: the union of the top N by prediction and the top N by actual points.
"""

import numpy as np
import polars as pl
from scipy.stats import spearmanr

# Relevant players per team at each position (starters plus likely bench/flex).
TOP_PER_TEAM = {"QB": 2, "RB": 4, "WR": 5, "TE": 2}


def top_n(position: str, teams: int) -> int:
    return TOP_PER_TEAM[position] * teams


def rank_correlation(df: pl.DataFrame, teams: int) -> dict[str, float]:
    """Mean Spearman correlation per position, averaged over seasons. df: season, position, pred, actual."""
    out: dict[str, list[float]] = {p: [] for p in TOP_PER_TEAM}
    for (season, position), g in df.group_by(["season", "position"]):
        if position not in TOP_PER_TEAM:
            continue
        n = top_n(position, teams)
        top_pred = set(g.sort("pred", descending=True).head(n)["player_id"])
        top_act = set(g.sort("actual", descending=True).head(n)["player_id"])
        sub = g.filter(pl.col("player_id").is_in(list(top_pred | top_act)))
        if sub.height > 2:
            out[position].append(float(spearmanr(sub["pred"], sub["actual"]).statistic))
    return {p: float(np.mean(v)) if v else float("nan") for p, v in out.items()}


def evaluate(df: pl.DataFrame, teams: int) -> dict[str, float]:
    """df needs: player_id, season, position, pred, actual."""
    err = (df["pred"] - df["actual"]).to_numpy()
    ranks = rank_correlation(df, teams)
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        **{f"rank_{p}": v for p, v in ranks.items()},
        "rank_avg": float(np.nanmean(list(ranks.values()))),
        "n": df.height,
    }
