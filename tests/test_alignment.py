import pandas as pd
import numpy as np
from research.build_targets import build_targets, TargetConfig


def test_targets_net_and_gross():
    dates = pd.date_range("2020-01-01", periods=30, freq="B")
    tickers = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    records = []
    for d in dates:
        for t in tickers:
            records.append((d, t, np.random.normal()))
    signals = pd.DataFrame(records, columns=["date", "ticker", "value_z"])
    signals["signal_name"] = "momentum"
    signals = signals[["date", "ticker", "signal_name", "value_z"]]
    regimes = pd.DataFrame({"date": dates, "regime_state": 0})
    universe_mask = pd.DataFrame({"date": list(dates) * len(tickers), "ticker": tickers * len(dates), "in_universe": True})
    weights = {0: {"momentum": 1.0}}
    cfg = TargetConfig(gross_leverage=1.0, max_weight=0.2, long_short_decile=0.2)
    targets = build_targets(signals, regimes, universe_mask, weights, cfg)
    by_date = targets.groupby("date")
    for _, grp in by_date:
        net = round(grp["target_weight"].sum(), 10)
        gross = grp["target_weight"].abs().sum()
        assert abs(net) < 1e-6
        assert gross <= cfg.gross_leverage + 1e-6
