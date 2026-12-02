# NflNeuralNet

A neural net that predicts fantasy football points (ESPN scoring) from NFL weekly player stats (1999–2026), ranks players, and picks a fantasy team.

See [milestones.md](milestones.md) for the plan and progress.

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (installs Python 3.12 and all dependencies)

## Setup

```bash
uv sync
```

## Running

```bash
uv run nflnn --help
uv run nflnn ingest            # download 1999-2026 NFL data into data/
uv run nflnn verify-scoring    # check our scoring against ESPN's official points
uv run nflnn baselines --rolling   # score baseline models -> reports/baselines.md
```

Exploration: `uv run jupyter lab notebooks/`

## Testing & linting

```bash
uv run pytest
uv run ruff check .
```

Data is downloaded into `data/` (git-ignored). Data source: [nflverse](https://github.com/nflverse/nflverse-data) (CC BY 4.0).
