"""Download nflverse data into data/raw/nflverse as parquet files.

Layout:
    data/raw/nflverse/<dataset>/<season>.parquet   per-season datasets
    data/raw/nflverse/<dataset>.parquet            whole-table datasets

Re-running is safe: finished past seasons are skipped. The current season and the
whole tables are refreshed each run because they change during the season.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import polars as pl

from nflnn.ingest.datasets import DATASETS, Dataset


@dataclass
class Result:
    dataset: str
    season: int | None
    status: str  # "downloaded", "skipped", "empty", or "failed: <reason>"
    rows: int = 0


def _write(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp)
    tmp.replace(path)  # atomic: a crash never leaves a half-written file


def _fetch(load: Callable[[], pl.DataFrame], path: Path, dataset: str, season: int | None) -> Result:
    try:
        df = load()
    except Exception as e:  # noqa: BLE001 - report any failure and keep going with other seasons
        return Result(dataset, season, f"failed: {type(e).__name__}: {e}")
    if df.height == 0:
        return Result(dataset, season, "empty")
    _write(df, path)
    return Result(dataset, season, "downloaded", df.height)


def ingest(
    start: int,
    end: int,
    raw_dir: Path,
    current: int,
    force: bool = False,
    datasets: Iterable[Dataset] = DATASETS,
    log: Callable[[str], None] = print,
) -> list[Result]:
    results: list[Result] = []
    for ds in datasets:
        if not ds.per_season:
            path = raw_dir / f"{ds.name}.parquet"
            refresh = force or not path.exists() or end >= current
            r = _fetch(ds.load, path, ds.name, None) if refresh else Result(ds.name, None, "skipped")
            results.append(r)
            log(f"{ds.name:<14} {'all':>5}  {r.status} {r.rows or ''}".rstrip())
            continue
        for season in range(max(start, ds.first_season), end + 1):
            path = raw_dir / ds.name / f"{season}.parquet"
            if path.exists() and not force and season < current:
                r = Result(ds.name, season, "skipped")
            else:
                r = _fetch(partial(ds.load, season), path, ds.name, season)
            results.append(r)
            if r.status != "skipped":
                log(f"{ds.name:<14} {season:>5}  {r.status} {r.rows or ''}".rstrip())
    return results
