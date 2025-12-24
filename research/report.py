from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd
from research.regime import regime_diagnostics
from research.fit_weights import compute_forward_returns


def _ic_by_signal(signals: pd.DataFrame, fwd: pd.Series) -> pd.DataFrame:
    merged = signals.set_index(["date", "ticker", "signal_name"])["value_z"].unstack("signal_name")
    merged = merged.join(fwd.rename("fwd_return"), how="inner")
    records = []
    for dt, df_day in merged.groupby(level=0):
        for signal in df_day.columns:
            if signal == "fwd_return":
                continue
            x = df_day[signal]
            y = df_day["fwd_return"]
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 5:
                continue
            corr = np.corrcoef(x[mask], y[mask])[0, 1]
            records.append((dt, signal, corr))
    return pd.DataFrame(records, columns=["date", "signal_name", "ic"])


def _ic_decay(signals: pd.DataFrame, prices: pd.DataFrame, max_horizon: int = 20) -> pd.DataFrame:
    res = []
    for h in range(1, max_horizon + 1):
        fwd = compute_forward_returns(prices, h)
        ic = _ic_by_signal(signals, fwd)
        if ic.empty:
            continue
        agg = ic.groupby("signal_name")["ic"].mean().reset_index()
        agg["horizon"] = h
        res.append(agg)
    if not res:
        return pd.DataFrame(columns=["signal_name", "horizon", "ic"])
    return pd.concat(res, ignore_index=True)


def _turnover(targets: pd.DataFrame) -> pd.DataFrame:
    if targets.empty:
        return pd.DataFrame(columns=["date", "turnover"])
    piv = targets.pivot(index="date", columns="ticker", values="target_weight").fillna(0.0).sort_index()
    diff = piv.diff().abs().sum(axis=1) * 0.5
    return diff.reset_index().rename(columns={0: "turnover"})


def generate_report(prices: pd.DataFrame, signals: pd.DataFrame, regimes: pd.DataFrame, targets: pd.DataFrame, horizon: int, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    fwd = compute_forward_returns(prices, horizon)
    ic = _ic_by_signal(signals, fwd)
    ic_decay = _ic_decay(signals, prices)
    turn = _turnover(targets)
    diag = regime_diagnostics(regimes, len([c for c in regimes.columns if c.startswith("p_state")])) if not regimes.empty else {}
    summary = {
        "dates": int(signals["date"].nunique()),
        "tickers": int(signals["ticker"].nunique()),
        "regimes": int(regimes["regime_state"].nunique() if "regime_state" in regimes else 0),
        "targets_days": int(targets["date"].nunique()) if not targets.empty else 0,
        "targets_count": int(len(targets)),
        "ic_mean": float(ic["ic"].mean()) if not ic.empty else 0.0,
        "turnover_mean": float(turn["turnover"].mean()) if not turn.empty else 0.0,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if diag:
        with open(os.path.join(out_dir, "regime_diagnostics.json"), "w", encoding="utf-8") as f:
            json.dump(diag, f, indent=2)
    ic.to_parquet(os.path.join(out_dir, "ic.parquet"), index=False)
    ic_decay.to_parquet(os.path.join(out_dir, "ic_decay.parquet"), index=False)
    turn.to_parquet(os.path.join(out_dir, "turnover.parquet"), index=False)
    targets.to_parquet(os.path.join(out_dir, "targets_preview.parquet"), index=False)
    regimes.to_parquet(os.path.join(out_dir, "regimes_preview.parquet"), index=False)
