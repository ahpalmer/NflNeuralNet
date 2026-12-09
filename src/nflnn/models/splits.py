"""Time-based train/validation/test splits by *target* season.

Training data is always earlier than the seasons being predicted, so a model never
"knows the future". The first target season is 2000 (1999 is history only).
"""

from dataclasses import dataclass

FIRST_TARGET = 2000
TRAIN_END = 2019
VALID = (2020, 2022)
TEST = (2023, 2025)


@dataclass(frozen=True)
class Split:
    name: str
    train: tuple[int, int]  # inclusive season range
    test: tuple[int, int]


def fixed_split() -> tuple[Split, Split]:
    """(validation split, test split). The test split is for one final check (M6)."""
    return (
        Split("validation 2020-2022", (FIRST_TARGET, TRAIN_END), VALID),
        Split("test 2023-2025", (FIRST_TARGET, VALID[1]), TEST),
    )


def rolling_splits(first: int = 2020, last: int = 2025) -> list[Split]:
    """Walk-forward: train through season Y-1, predict season Y, for each Y in [first, last]."""
    return [Split(f"rolling {y}", (FIRST_TARGET, y - 1), (y, y)) for y in range(first, last + 1)]
