import pandas as pd
import numpy as np
from research.signals import compute_signals, SignalsConfig


def test_signals_no_lookahead():
    dates = pd.date_range("2020-01-01", periods=260, freq="B")
    prices = pd.DataFrame({"date": list(dates), "ticker": ["AAA"] * len(dates), "close": np.linspace(10, 20, len(dates)), "volume": 1e6})
    mask = pd.DataFrame({"date": dates, "ticker": "AAA", "in_universe": True})
    sig_a = compute_signals(prices, mask, SignalsConfig((0.01, 0.99)))
    shifted_prices = prices.copy()
    shifted_prices.loc[shifted_prices["date"] >= dates[200], "close"] *= 2
    sig_b = compute_signals(shifted_prices, mask, SignalsConfig((0.01, 0.99)))
    early = sig_a[sig_a["date"] < dates[150]].reset_index(drop=True)
    early_b = sig_b[sig_b["date"] < dates[150]].reset_index(drop=True)
    pd.testing.assert_frame_equal(early, early_b)
