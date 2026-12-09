"""Command-line entry point: `uv run nflnn <command>`."""

import argparse
from pathlib import Path

DATA_DIR = Path("data")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nflnn",
        description="NFL fantasy football neural net (1999-2026 weekly data).",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    ingest = sub.add_parser("ingest", help="Download NFL data into data/raw (M2)")
    ingest.add_argument("--start", type=int, default=1999, help="first season (default 1999)")
    ingest.add_argument("--end", type=int, default=None, help="last season (default: current)")
    ingest.add_argument("--force", action="store_true", help="re-download everything")
    ingest.add_argument("--only", nargs="+", metavar="DATASET", help="only these datasets")
    verify = sub.add_parser("verify-scoring", help="Check our scoring against ESPN's official points (M3)")
    verify.add_argument("--seasons", type=int, nargs="+", default=[2024, 2025])
    verify.add_argument("--weeks", type=int, default=3, help="random regular-season weeks per season")
    verify.add_argument("--seed", type=int, default=None, help="random seed (default: random)")
    verify.add_argument("--season-top", type=int, default=25,
                        help="also compare season totals for ESPN's top N players")
    verify.add_argument("--min-match", type=float, default=0.995,
                        help="pass if at least this share matches exactly (default 0.995). "
                             "ESPN and nflverse occasionally record a stat differently.")
    base = sub.add_parser("baselines", help="Score the baseline models (M4/M5)")
    base.add_argument("--features", choices=["base", "full", "both"], default="both")
    base.add_argument("--rolling", action="store_true",
                      help="also run walk-forward validation (train through Y-1, predict Y) for 2020-2025")
    sub.add_parser("train", help="Train models (M4-M6)")
    rank = sub.add_parser("rank", help="Rank players for a season (M7)")
    rank.add_argument("--season", type=int, required=True)
    draft = sub.add_parser("draft", help="Simulate a draft for a season (M7)")
    draft.add_argument("--season", type=int, required=True)
    return parser


def run_ingest(args: argparse.Namespace) -> int:
    from nflnn.ingest.datasets import DATASETS, current_season
    from nflnn.ingest.download import ingest
    from nflnn.ingest.quality import build_player_week, quality_report

    raw = DATA_DIR / "raw" / "nflverse"
    processed = DATA_DIR / "processed"
    current = current_season()
    end = args.end or current
    datasets = [d for d in DATASETS if not args.only or d.name in args.only]
    if args.only and len(datasets) != len(args.only):
        known = ", ".join(d.name for d in DATASETS)
        print(f"Unknown dataset in {args.only}. Known: {known}")
        return 2

    print(f"Ingesting seasons {args.start}-{end} into {raw} (current season: {current})")
    results = ingest(args.start, end, raw, current, force=args.force, datasets=datasets)
    failed = [r for r in results if r.status.startswith("failed")]
    done = sum(r.status == "downloaded" for r in results)
    skipped = sum(r.status == "skipped" for r in results)
    print(f"\nDownloaded {done}, skipped {skipped} (already on disk), failed {len(failed)}")
    for r in failed:
        print(f"  FAILED {r.dataset} {r.season}: {r.status}")

    print("Building data/processed/player_week.parquet and quality report...")
    pw, dropped = build_player_week(raw)
    processed.mkdir(parents=True, exist_ok=True)
    if not pw.is_empty():
        pw.write_parquet(processed / "player_week.parquet")
    report, issues = quality_report(raw, pw, current, dropped)
    (processed / "quality_report.md").write_text(report)
    print(f"Quality report: {processed / 'quality_report.md'} ({len(issues)} problem(s))")
    for i in issues:
        print(f"  ⚠️ {i}")
    return 1 if failed else 0


def run_verify_scoring(args: argparse.Namespace) -> int:
    import random

    import polars as pl

    from nflnn.scoring.espn import score_seasons, score_weeks
    from nflnn.scoring.verify import (
        compare,
        espn_points,
        fetch_espn_season,
        fetch_espn_week,
        load_id_crosswalk,
    )

    raw = DATA_DIR / "raw" / "nflverse"
    cache = DATA_DIR / "raw" / "espn" / "verify"
    pw = pl.read_parquet(DATA_DIR / "processed" / "player_week.parquet")
    pw = score_weeks(pw.filter(pl.col("season").is_in(args.seasons)))
    names = pw.group_by("player_id").agg(pl.col("player_display_name").last())
    ids = load_id_crosswalk(raw)
    rng = random.Random(args.seed)

    results = []
    for season in args.seasons:
        reg = pw.filter((pl.col("season") == season) & (pl.col("season_type") == "REG"))
        weeks = sorted(rng.sample(sorted(reg["week"].unique().to_list()), args.weeks))
        for week in weeks:
            espn = espn_points(fetch_espn_week(season, week, cache), week)
            ours = reg.filter(pl.col("week") == week).select(
                ["player_id", "player_display_name", "fantasy_points"])
            results.append(compare(f"{season} week {week}", espn, ours, ids))
        if args.season_top:
            espn = espn_points(fetch_espn_season(season, args.season_top, cache), 0)
            ours = score_seasons(reg).join(names, on="player_id")
            results.append(compare(f"{season} season totals (top {args.season_top})", espn, ours, ids))

    total = sum(r.compared for r in results)
    exact = sum(r.exact for r in results)
    for r in results:
        print(f"{r.label:<32} compared {r.compared:>4}  exact {r.exact:>4}  "
              f"mismatches {len(r.mismatches)}  unmatched {len(r.unmatched)}")
        for name, espn_pts, ours_pts in r.mismatches:
            print(f"    MISMATCH {name}: ESPN {espn_pts} vs ours {ours_pts}")
        for name, espn_pts in r.unmatched:
            print(f"    UNMATCHED {name}: ESPN {espn_pts} (not found in nflverse)")
    unmatched = sum(len(r.unmatched) for r in results)
    rate = exact / total if total else 0.0
    print(f"\nTotal: {exact}/{total} exact matches ({rate:.2%}), {unmatched} ESPN players not found")
    ok = total > 0 and rate >= args.min_match and unmatched == 0
    print("PASS" if ok else f"FAIL (need {args.min_match:.1%} exact and every ESPN scorer found)")
    if ok and exact < total:
        print("Mismatches above are stat differences between ESPN and nflverse, not scoring rules.")
    return 0 if ok else 1


def load_examples() -> dict[str, tuple["pl.DataFrame", list[str]]]:  # noqa: F821
    """Build both example tables. Returns {"base": (M4 table, features), "full": (M5 table, features)}."""
    import polars as pl

    from nflnn.features.build import (
        BASE_FEATURES,
        FULL_FEATURES,
        build_base_examples,
        build_full_examples,
    )
    from nflnn.features.season import load_player_seasons, season_rosters
    from nflnn.features.usage import (
        load_raw,
        player_usage,
        seasons_missing_targets,
        team_context,
    )

    raw = DATA_DIR / "raw" / "nflverse"
    processed = DATA_DIR / "processed"
    weeks = pl.read_parquet(processed / "player_week.parquet")
    seasons = load_player_seasons(DATA_DIR)
    rosters = season_rosters(raw)
    players = pl.read_parquet(raw / "players.parquet")
    team_weeks = load_raw(raw, "team_stats")
    targets = list(range(2000, int(seasons["season"].max()) + 1))

    base = build_base_examples(seasons, rosters, players, targets)
    no_targets = seasons_missing_targets(weeks)
    usage = player_usage(weeks, team_weeks, load_raw(raw, "snap_counts"), players)
    ctx = team_context(team_weeks, load_raw(raw, "schedules"))
    full = build_full_examples(seasons, usage, ctx, rosters, players, targets, no_targets)
    base.write_parquet(processed / "examples_base.parquet")
    full.write_parquet(processed / "examples.parquet")
    print(f"Seasons with no target data in nflverse (set to null): {no_targets}")
    return {"base": (base, BASE_FEATURES), "full": (full, FULL_FEATURES)}


def run_baselines(args: argparse.Namespace) -> int:
    import polars as pl
    import yaml

    from nflnn.models.run_baselines import run, summarize_rolling, to_markdown
    from nflnn.models.splits import fixed_split, rolling_splits

    teams = yaml.safe_load(Path("config/scoring/espn.yaml").read_text())["roster"]["teams"]
    tables = load_examples()
    validation, _test = fixed_split()
    splits = [validation] + (rolling_splits() if args.rolling else [])
    all_results = []
    for label, (examples, features) in tables.items():
        if args.features != "both" and label != args.features:
            continue
        print(f"{label}: {examples.height:,} examples, {len(features)} features")
        # [full] also predicts rookies. Score veterans separately so [full] can be
        # compared with [base] on the same group of players.
        subsets = {"veterans only": pl.col("is_rookie") == 0} if label == "full" else None
        res = run(examples, features, splits, teams, subsets)
        if args.rolling:
            res = pl.concat([res.filter(~pl.col("split").str.starts_with("rolling")), summarize_rolling(res)])
        all_results.append(res.with_columns((pl.col("model") + f" [{label}]").alias("model")))
    results = pl.concat(all_results).sort("split", maintain_order=True)
    md = to_markdown(results)
    out = Path("reports") / "baselines.md"
    out.parent.mkdir(exist_ok=True)
    flags = (" --rolling" if args.rolling else "") + (f" --features {args.features}" if args.features != "both" else "")
    header = (
        "# Baseline results\n\n"
        f"Generated by `uv run nflnn baselines{flags}`. "
        f"Target: regular-season ESPN PPR points. {teams}-team league for rank metrics.\n\n"
        "- **[base]** = M4 features (last 3 seasons' points/games/PPG, age, experience, position), "
        "veterans only. **[full]** = M5 features (adds per-game rates, usage shares, team context, "
        "draft capital) and drafted rookies.\n"
        "- [full] also predicts rookies, which past-points baselines can only guess as 0. "
        "**(veterans only)** rows score the [full] models on the same players as [base], "
        "so those are the fair comparison of feature sets.\n"
        "- **MAE / RMSE**: average miss in fantasy points (lower is better).\n"
        "- **rank**: Spearman rank correlation within each position among the relevant players "
        "(top N by prediction or actual; higher is better, 1.0 = perfect order).\n"
        "- **rolling**: train through season Y-1, predict Y, for Y = 2020..2025; averaged. "
        "This touches the 2023-2025 seasons, so the fixed-split test check in M6 stays the final word.\n\n"
    )
    out.write_text(header + md)
    print(md)
    print(f"Wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "ingest":
        return run_ingest(args)
    if args.command == "verify-scoring":
        return run_verify_scoring(args)
    if args.command == "baselines":
        return run_baselines(args)
    print(f"'{args.command}' is not implemented yet. See milestones.md.")
    return 1
