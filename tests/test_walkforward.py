import pandas as pd
from research.walkforward import build_folds, WalkConfig

def test_build_folds_monotonic():
    dates = pd.date_range("2018-01-01", periods=800, freq="B")
    folds = build_folds(dates, WalkConfig(train_years=2, val_months=6))
    assert len(folds) > 0
    for start, train_end, val_end, test_end in folds:
        assert start < train_end < val_end < test_end
