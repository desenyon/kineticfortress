from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import pandas as pd


@dataclass
class WalkConfig:
    train_years: int
    val_months: int


def build_folds(dates: pd.DatetimeIndex, config: WalkConfig) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    dates = pd.DatetimeIndex(sorted(dates.unique()))
    folds = []
    if len(dates) == 0:
        return folds
    start = dates.min()
    while True:
        train_end = start + pd.DateOffset(years=config.train_years) - pd.DateOffset(days=1)
        val_end = train_end + pd.DateOffset(months=config.val_months)
        test_end = val_end + pd.DateOffset(months=config.val_months)
        if test_end > dates.max():
            break
        folds.append((start, train_end, val_end, test_end))
        start = start + pd.DateOffset(months=config.val_months)
    return folds
