from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


@dataclass
class WeightConfig:
    ridge_alpha: float
    abs_weight_cap: float
    horizon_days: int


def compute_forward_returns(prices: pd.DataFrame, horizon: int) -> pd.Series:
    df = prices.sort_values(["ticker", "date"])
    df["fwd_return"] = df.groupby("ticker")["close"].transform(lambda s: s.shift(-horizon) / s - 1)
    return df.set_index(["date", "ticker"])["fwd_return"]


def fit_weights_by_regime(signals: pd.DataFrame, prices: pd.DataFrame, regimes: pd.DataFrame, folds: List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]], config: WeightConfig) -> Dict[int, Dict[str, float]]:
    signals_wide = signals.set_index(["date", "ticker", "signal_name"])["value_z"].unstack("signal_name")
    fwd = compute_forward_returns(prices, config.horizon_days)
    data = signals_wide.join(fwd.rename("label"), how="inner")
    regimes_idx = regimes.set_index("date").sort_index()
    signal_names = list(signals_wide.columns)
    state_cols = [c for c in regimes_idx.columns if c.startswith("p_state")]
    n_states = len(state_cols) if state_cols else int(regimes_idx["regime_state"].max() + 1 if "regime_state" in regimes_idx else 0)
    weights_final: Dict[int, Dict[str, float]] = {}
    for fold in folds:
        train_start, train_end, _, _ = fold
        idx = data.index.get_level_values(0)
        df_fold = data.loc[(idx >= train_start) & (idx <= train_end)]
        if df_fold.empty:
            continue
        dates = df_fold.index.get_level_values(0)
        for regime_id in range(n_states):
            p_col = f"p_state{regime_id}"
            if p_col in regimes_idx.columns:
                weights = regimes_idx.reindex(dates)[p_col].fillna(0.0).to_numpy()
            else:
                state = regimes_idx.reindex(dates)["regime_state"].fillna(-1)
                weights = (state == regime_id).astype(float).to_numpy()
            X = df_fold[signal_names].to_numpy()
            y = df_fold["label"].to_numpy()
            mask = np.isfinite(X).all(axis=1) & np.isfinite(y) & (weights > 0)
            if not mask.any():
                continue
            X = X[mask]
            y = y[mask]
            w = weights[mask]
            model = Ridge(alpha=config.ridge_alpha, fit_intercept=False)
            model.fit(X, y, sample_weight=w)
            coef = model.coef_.astype(float)
            total = np.sum(np.abs(coef))
            if total > config.abs_weight_cap and total > 0:
                coef = coef * (config.abs_weight_cap / total)
            weights_final[regime_id] = {name: float(val) for name, val in zip(signal_names, coef)}
    return weights_final
