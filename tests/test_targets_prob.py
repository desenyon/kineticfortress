import pandas as pd
from research.build_targets import build_targets, TargetConfig

def test_targets_probability_weighted():
    dates = pd.date_range("2020-01-01", periods=5, freq="B")
    universe_mask = pd.DataFrame({"date": list(dates) * 2, "ticker": ["A", "B"] * len(dates), "in_universe": True})
    signals = []
    for d in dates:
        signals.append((d, "A", "momentum", 1.0))
        signals.append((d, "B", "momentum", 0.0))
    signals = pd.DataFrame(signals, columns=["date", "ticker", "signal_name", "value_z"])
    regimes = pd.DataFrame({"date": dates, "p_state0": 0.25, "p_state1": 0.75, "regime_state": 1})
    weights = {0: {"momentum": 1.0}, 1: {"momentum": 3.0}}
    cfg = TargetConfig(gross_leverage=1.0, max_weight=0.5, long_short_decile=0.5)
    targets = build_targets(signals, regimes, universe_mask, weights, cfg)
    if targets.empty:
        assert False
    weights_a = targets[targets["ticker"] == "A"]["target_weight"].iloc[0]
    assert weights_a > 0
