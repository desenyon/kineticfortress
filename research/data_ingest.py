from __future__ import annotations
import pathlib
from typing import Iterable, Optional
import numpy as np
import pandas as pd


REQUIRED_COLS = ["date", "ticker", "open", "high", "low", "close", "volume"]


def _validate_columns(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(REQUIRED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"price data missing columns: {missing}")
    df = df[REQUIRED_COLS]
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna()
    return df


def load_price_data(path: Optional[str], start: str, end: str, tickers: Optional[Iterable[str]] = None, seed: int = 11) -> pd.DataFrame:
    start_date = pd.Timestamp(start)
    end_date = pd.Timestamp(end)
    if path:
        p = pathlib.Path(path)
        if p.exists():
            if p.suffix.lower() in {".parquet", ".pq"}:
                df = pd.read_parquet(p)
            else:
                df = pd.read_csv(p, parse_dates=["date"])
            df = _validate_columns(df)
            df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
            return df.sort_values(["date", "ticker"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    days = pd.date_range(start=start_date, end=end_date, freq="B")
    tickers_list = list(tickers) if tickers is not None else [f"T{i:03d}" for i in range(1, 201)]
    records = []
    for t in tickers_list:
        price = float(50 + rng.normal(scale=1.0))
        vol_scale = float(rng.uniform(5e5, 5e6))
        for d in days:
            shock = float(rng.normal(scale=0.012))
            price = max(1.0, price * np.exp(shock))
            volume = max(1.0, vol_scale * abs(rng.normal(loc=1.0, scale=0.3)))
            open_px = price * (1 + float(rng.normal(scale=0.0025)))
            close_px = price * (1 + float(rng.normal(scale=0.0025)))
            high_px = max(open_px, close_px) * 1.0015
            low_px = min(open_px, close_px) * 0.9985
            records.append((d, t, open_px, high_px, low_px, close_px, volume))
    df = pd.DataFrame(records, columns=REQUIRED_COLS)
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)
