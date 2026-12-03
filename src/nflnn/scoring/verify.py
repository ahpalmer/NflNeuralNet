"""Check our scoring against ESPN's official fantasy points.

ESPN's fantasy API is unofficial and undocumented. Responses are cached under
data/raw/espn/verify so re-runs don't hit ESPN again.
"""

import json
import re
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

API = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}/segments/0/leaguedefaults/3?view=kona_player_info{period}"
SKILL_SLOTS = [0, 2, 4, 6]  # QB, RB, WR, TE lineup slots


def _get(url: str, flt: dict, cache: Path) -> dict:
    if not cache.exists():
        req = urllib.request.Request(url, headers={
            "x-fantasy-filter": json.dumps(flt), "User-Agent": "nflnn"})
        with urllib.request.urlopen(req, timeout=120) as r:
            body = r.read()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(body)
    return json.loads(cache.read_text())


def fetch_espn_week(season: int, week: int, cache_dir: Path) -> dict:
    # ESPN rejects a `limit` without a sort (HTTP 400).
    flt = {"players": {
        "filterSlotIds": {"value": SKILL_SLOTS},
        "filterStatsForCurrentSeasonScoringPeriodId": {"value": [week]},
        "limit": 2000,
        "sortAppliedStatTotalForScoringPeriodId": {"sortAsc": False, "sortPriority": 1, "value": week},
    }}
    url = API.format(season=season, period=f"&scoringPeriodId={week}")
    return _get(url, flt, cache_dir / f"espn_{season}_wk{week}.json")


def fetch_espn_season(season: int, top: int, cache_dir: Path) -> dict:
    flt = {"players": {
        "filterSlotIds": {"value": SKILL_SLOTS},
        "filterStatsForSourceIds": {"value": [0]},
        "filterStatsForSplitTypeIds": {"value": [0]},
        "filterStatsForExternalIds": {"value": [season]},
        "limit": top,
        "sortAppliedStatTotal": {"sortAsc": False, "sortPriority": 1, "value": f"00{season}"},
    }}
    return _get(API.format(season=season, period=""), flt, cache_dir / f"espn_{season}_season_top{top}.json")


def espn_points(payload: dict, period: int) -> pl.DataFrame:
    """ESPN actual points per player. period = week number, or 0 for the season total."""
    split = 1 if period else 0
    rows = []
    for entry in payload.get("players", []):
        p = entry["player"]
        for s in p.get("stats", []):
            if (s.get("statSourceId") == 0 and s.get("statSplitTypeId") == split
                    and s.get("scoringPeriodId") == period):
                rows.append({"espn_id": str(p["id"]), "name": p["fullName"],
                             "name_key": name_key(p["fullName"]),
                             "espn_points": round(s.get("appliedTotal", 0.0), 2)})
    schema = {"espn_id": pl.Utf8, "name": pl.Utf8, "name_key": pl.Utf8, "espn_points": pl.Float64}
    return pl.DataFrame(rows, schema=schema)


def name_key(name: str) -> str:
    """Normalize names so "James Cook III" matches "James Cook", "D'Andre" matches "DAndre"."""
    n = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"[.'\-]", "", n)
    return re.sub(r"\s+(jr|sr|ii|iii|iv|v)$", "", n).strip()


@dataclass
class Comparison:
    label: str
    compared: int = 0
    mismatches: list[tuple[str, float, float]] = field(default_factory=list)
    unmatched: list[tuple[str, float]] = field(default_factory=list)  # ESPN players with points we couldn't find

    @property
    def exact(self) -> int:
        return self.compared - len(self.mismatches)


def compare(label: str, espn: pl.DataFrame, ours: pl.DataFrame, ids: pl.DataFrame) -> Comparison:
    """Compare ESPN points to ours.

    ours: player_id, player_display_name, fantasy_points. ids: gsis_id, espn_id crosswalk.
    Players are matched by ESPN ID, then by normalized name if the name is unique.
    """
    ours = ours.join(ids, left_on="player_id", right_on="gsis_id", how="left").with_columns(
        pl.col("player_display_name").map_elements(name_key, return_dtype=pl.Utf8).alias("name_key"))
    by_id = ours.drop_nulls("espn_id").group_by("espn_id").agg(pl.col("fantasy_points").sum().alias("by_id"))
    by_name = (ours.group_by("name_key").agg(pl.col("fantasy_points").first().alias("by_name"), pl.len().alias("n"))
               .filter(pl.col("n") == 1).drop("n"))
    j = (espn.join(by_id, on="espn_id", how="left").join(by_name, on="name_key", how="left")
         .with_columns(pl.coalesce("by_id", "by_name").alias("ours")))
    c = Comparison(label)
    for r in j.iter_rows(named=True):
        if r["ours"] is None:
            # ESPN lists every rostered player; ones with 0 points simply didn't play.
            if r["espn_points"] != 0:
                c.unmatched.append((r["name"], r["espn_points"]))
            continue
        c.compared += 1
        if abs(r["ours"] - r["espn_points"]) > 0.011:
            c.mismatches.append((r["name"], r["espn_points"], round(r["ours"], 2)))
    return c


def load_id_crosswalk(raw_dir: Path) -> pl.DataFrame:
    return (pl.read_parquet(raw_dir / "ff_playerids.parquet", columns=["gsis_id", "espn_id"])
            .drop_nulls()
            .with_columns(pl.col("espn_id").cast(pl.Utf8).str.replace(r"\.0$", ""))
            .unique("gsis_id"))
