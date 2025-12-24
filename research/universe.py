from __future__ import annotations
from dataclasses import dataclass
import pandas as pd


@dataclass
class UniverseConfig:
    price_min: float
    adv_min: float
    adv_lookback: int
    min_history: int
    base_universe: list[str]


class UniverseBuilder:
    def __init__(self, config: UniverseConfig):
        self.config = config

    def build_mask(self, prices: pd.DataFrame) -> pd.DataFrame:
        df = prices.sort_values(["ticker", "date"]).copy()
        if self.config.base_universe:
            df = df[df["ticker"].isin(self.config.base_universe)]
        df["dollar_vol"] = df["close"] * df["volume"]
        df["adv"] = df.groupby("ticker")["dollar_vol"].transform(lambda s: s.rolling(self.config.adv_lookback, min_periods=self.config.adv_lookback).mean().shift(1))
        df["history"] = df.groupby("ticker")["date"].transform(lambda s: s.rank(method="first"))
        eligible = (df["close"] > self.config.price_min) & (df["adv"] > self.config.adv_min) & (df["history"] >= self.config.min_history)
        mask = df[["date", "ticker"]].copy()
        mask["in_universe"] = eligible.fillna(False).astype(bool)
        return mask

    def save(self, mask: pd.DataFrame, path: str) -> None:
        pd.DataFrame(mask).to_parquet(path, index=False)
