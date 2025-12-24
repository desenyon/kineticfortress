import pandas as pd
from research.universe import UniverseBuilder, UniverseConfig

def test_universe_requires_history():
    dates = pd.date_range("2020-01-01", periods=5, freq="B")
    df = pd.DataFrame({"date": list(dates) * 2, "ticker": ["AAA"] * 5 + ["BBB"] * 5, "close": 10.0, "volume": 1e6})
    cfg = UniverseConfig(price_min=5.0, adv_min=1.0, adv_lookback=2, min_history=4, base_universe=[])
    mask = UniverseBuilder(cfg).build_mask(df)
    first = mask[mask["ticker"] == "AAA"].sort_values("date")["in_universe"].tolist()
    assert first[:3] == [False, False, False]
