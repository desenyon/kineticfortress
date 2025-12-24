from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.cluster import KMeans


@dataclass
class RegimeConfig:
    states: int
    regime_features: list[str]
    model: Literal["hmm", "kmeans"]
    seed: int


def build_regime_features(prices: pd.DataFrame, universe_mask: pd.DataFrame) -> pd.DataFrame:
    prices = prices.sort_values(["date", "ticker"])
    mask = universe_mask[universe_mask["in_universe"]]
    close_pivot = prices.pivot(index="date", columns="ticker", values="close").sort_index()
    returns = close_pivot.pct_change()
    in_universe = mask.pivot(index="date", columns="ticker", values="in_universe").reindex(close_pivot.index).fillna(False)
    masked_returns = returns.where(in_universe)
    market_ret = masked_returns.mean(axis=1)
    vol21 = market_ret.rolling(21, min_periods=10).std()
    vol63 = market_ret.rolling(63, min_periods=20).std()
    dispersion = masked_returns.std(axis=1)
    corr_vals = []
    idx = masked_returns.index
    for i, _ in enumerate(idx):
        window = masked_returns.iloc[max(0, i - 62): i + 1]
        if len(window) < 20:
            corr_vals.append(np.nan)
            continue
        w = window.dropna(axis=1, how="all")
        if w.shape[1] < 2:
            corr_vals.append(np.nan)
            continue
        arr = w.fillna(0.0).to_numpy()
        cov = np.corrcoef(arr, rowvar=False)
        eig = np.linalg.eigvalsh(cov)
        eig = np.sort(np.real(eig))
        corr_vals.append(float(eig[-1] / eig.sum()) if eig.sum() != 0 else np.nan)
    corr_proxy = pd.Series(corr_vals, index=idx)
    ma200 = market_ret.rolling(200, min_periods=60).mean()
    trend = market_ret - ma200
    features = pd.DataFrame({"vol21": vol21, "vol63": vol63, "dispersion": dispersion, "corr_proxy": corr_proxy, "trend": trend})
    return features.dropna()


def fit_regime_model(features: pd.DataFrame, config: RegimeConfig) -> tuple[pd.DataFrame, object]:
    X = features.values
    mean = np.nanmean(X, axis=0)
    std = np.nanstd(X, axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    X = np.nan_to_num(X)
    if config.model == "kmeans":
        model = KMeans(n_clusters=config.states, random_state=config.seed, n_init="auto")
        labels = model.fit_predict(X)
        probs = np.zeros((len(labels), config.states))
        probs[np.arange(len(labels)), labels] = 1.0
    else:
        model = GaussianHMM(n_components=config.states, covariance_type="diag", random_state=config.seed, n_iter=200, min_covar=1e-6)
        model.fit(X)
        labels = model.predict(X)
        probs = model.predict_proba(X)
    out = features.copy()
    out["regime_state"] = labels
    for i in range(config.states):
        out[f"p_state{i}"] = probs[:, i]
    return out.reset_index(), model


def regime_diagnostics(regimes: pd.DataFrame, states: int) -> dict:
    df = regimes.sort_values("date")
    trans = np.zeros((states, states))
    prev = df["regime_state"].to_numpy()
    for i in range(len(prev) - 1):
        a = int(prev[i])
        b = int(prev[i + 1])
        if 0 <= a < states and 0 <= b < states:
            trans[a, b] += 1
    row_sums = trans.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    trans = trans / row_sums
    durations = []
    last_state = prev[0] if len(prev) else 0
    run = 1
    for s in prev[1:]:
        if s == last_state:
            run += 1
        else:
            durations.append(run)
            run = 1
            last_state = s
    if len(prev):
        durations.append(run)
    return {"transition": trans.tolist(), "avg_duration": float(np.mean(durations)) if durations else 0.0}


def save_regimes(regimes: pd.DataFrame, path: str) -> None:
    regimes.to_parquet(path, index=False)
