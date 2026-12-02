"""Map old team abbreviations to the franchise's current one, so a team's history lines up."""

import polars as pl

# Relocations since 1999. nflverse uses "LA" for the Rams.
RELOCATIONS = {
    "STL": "LA",   # Rams: St. Louis -> Los Angeles (2016)
    "LAR": "LA",   # alternate Rams code used by some sources (e.g., ESPN)
    "SD": "LAC",   # Chargers: San Diego -> Los Angeles (2017)
    "OAK": "LV",   # Raiders: Oakland -> Las Vegas (2020)
}


def normalize_team(code: str | None) -> str | None:
    if code is None:
        return None
    return RELOCATIONS.get(code, code)


def normalize_team_expr(column: str) -> pl.Expr:
    """Polars version of normalize_team for a whole column."""
    return pl.col(column).replace(RELOCATIONS)
