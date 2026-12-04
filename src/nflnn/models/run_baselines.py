"""Fit every baseline on each split and collect the scores."""

import polars as pl

from nflnn.models.baselines import BASELINES
from nflnn.models.evaluate import evaluate
from nflnn.models.splits import Split


def in_range(rng: tuple[int, int]) -> pl.Expr:
    return pl.col("season").is_between(rng[0], rng[1])


def run(examples: pl.DataFrame, features: list[str], splits: list[Split], teams: int,
        eval_subsets: dict[str, pl.Expr] | None = None) -> pl.DataFrame:
    """Fit each baseline on each split's training seasons and score its test seasons.

    eval_subsets: extra {label: filter} groups of test rows to score separately
    (models are still trained on all training rows).
    """
    rows = []
    for split in splits:
        train = examples.filter(in_range(split.train))
        test = examples.filter(in_range(split.test))
        for name, model in BASELINES.items():
            pred = model(train, test, features)
            scored = test.select("player_id", "season", "position", pl.col("target_points").alias("actual"))
            scored = scored.with_columns(pl.Series("pred", pred))
            rows.append({"split": split.name, "model": name, **evaluate(scored, teams)})
            for label, expr in (eval_subsets or {}).items():
                mask = test.select(expr.alias("m"))["m"]
                rows.append({"split": split.name, "model": f"{name} ({label})",
                             **evaluate(scored.filter(mask), teams)})
    return pl.DataFrame(rows)


def summarize_rolling(results: pl.DataFrame) -> pl.DataFrame:
    """Average the per-season rolling results into one row per model."""
    rolling = results.filter(pl.col("split").str.starts_with("rolling"))
    metric_cols = [c for c in results.columns if c not in ("split", "model", "n")]
    return (
        rolling.group_by("model", maintain_order=True)
        .agg(*[pl.col(c).mean() for c in metric_cols], pl.col("n").sum())
        .with_columns(pl.lit("rolling 2020-2025 (mean)").alias("split"))
        .select(results.columns)
    )


def to_markdown(results: pl.DataFrame) -> str:
    cols = ["model", "mae", "rmse", "rank_QB", "rank_RB", "rank_WR", "rank_TE", "rank_avg", "n"]
    lines = []
    for split in results["split"].unique(maintain_order=True):
        sub = results.filter(pl.col("split") == split)
        lines += [f"### {split}", "",
                  "| model | MAE | RMSE | rank QB | rank RB | rank WR | rank TE | rank avg | players |",
                  "|---|---|---|---|---|---|---|---|---|"]
        best_mae = sub["mae"].min()
        best_rank = sub["rank_avg"].max()
        for r in sub.select(cols).iter_rows(named=True):
            mae = f"**{r['mae']:.1f}**" if r["mae"] == best_mae else f"{r['mae']:.1f}"
            avg = f"**{r['rank_avg']:.3f}**" if r["rank_avg"] == best_rank else f"{r['rank_avg']:.3f}"
            lines.append(
                f"| {r['model']} | {mae} | {r['rmse']:.1f} | {r['rank_QB']:.3f} | {r['rank_RB']:.3f} | "
                f"{r['rank_WR']:.3f} | {r['rank_TE']:.3f} | {avg} | {r['n']} |"
            )
        lines.append("")
    return "\n".join(lines)
