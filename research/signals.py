from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np
import pandas as pd


@dataclass
class SignalsConfig:
    winsor_limits: tuple[float, float]
    sector_neutral: bool = False


def _log_diff(s: pd.Series) -> pd.Series:
    return s.apply(np.log).diff()


def compute_signals(prices: pd.DataFrame, universe_mask: pd.DataFrame, config: SignalsConfig, sectors: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    df = prices.sort_values(["ticker", "date"]).set_index(["date", "ticker"]).sort_index()
    mask = universe_mask.set_index(["date", "ticker"]).sort_index()["in_universe"].reindex(df.index).fillna(False)
    closes = df["close"]
    log_ret = closes.groupby(level=1).transform(_log_diff)
    momentum = closes.groupby(level=1).transform(lambda s: s.shift(21) / s.shift(252) - 1)
    reversal = closes.groupby(level=1).transform(lambda s: -(s / s.shift(5) - 1))
    vol63 = log_ret.groupby(level=1).transform(lambda s: s.rolling(63, min_periods=40).std())
    low_vol = -vol63
    ma200 = closes.groupby(level=1).transform(lambda s: s.rolling(200, min_periods=120).mean())
    trend_stability = (closes > ma200).groupby(level=1).transform(lambda s: s.rolling(200, min_periods=120).mean())
    feature_stack = pd.DataFrame({"momentum": momentum, "reversal": reversal, "low_vol": low_vol, "trend_stability": trend_stability})
    feature_stack = feature_stack.where(mask)
    feature_stack = feature_stack.dropna(how="all")
    stacked = feature_stack.stack()
    stacked.name = "raw"
    stacked = stacked.reset_index().rename(columns={"level_2": "signal_name"})
    def winsor(group: pd.Series) -> pd.Series:
        lower = group.quantile(config.winsor_limits[0])
        upper = group.quantile(config.winsor_limits[1])
        return group.clip(lower=lower, upper=upper)
    stacked["raw"] = stacked.groupby(["date", "signal_name"])["raw"].transform(winsor)
    def z(group: pd.Series) -> pd.Series:
        mean = group.mean()
        std = group.std(ddof=0)
        if std == 0 or np.isnan(std):
            return pd.Series(np.zeros(len(group)), index=group.index)
        return (group - mean) / std
    stacked["value_z"] = stacked.groupby(["date", "signal_name"])["raw"].transform(z)
    if config.sector_neutral and sectors:
        sector_map = pd.Series(sectors)
        stacked["sector"] = stacked["ticker"].map(sector_map)
        stacked["value_z"] = stacked.groupby(["date", "signal_name", "sector"], group_keys=False)["value_z"].transform(lambda s: s - s.mean())
        stacked = stacked.drop(columns=["sector"])
    return stacked[["date", "ticker", "signal_name", "value_z"]]
