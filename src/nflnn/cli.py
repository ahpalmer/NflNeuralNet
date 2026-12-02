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


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "ingest":
        return run_ingest(args)
    print(f"'{args.command}' is not implemented yet. See milestones.md.")
    return 1
