from nflnn.cli import build_parser, main


def test_help_runs_without_command():
    assert main([]) == 0


def test_rank_requires_season():
    args = build_parser().parse_args(["rank", "--season", "2026"])
    assert args.season == 2026
