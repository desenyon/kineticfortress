from __future__ import annotations
from dataclasses import dataclass
import math
import pandas as pd


@dataclass
class TargetConfig:
    gross_leverage: float
    max_weight: float
    long_short_decile: float


def build_targets(signals: pd.DataFrame, regimes: pd.DataFrame, universe_mask: pd.DataFrame, weights_by_regime: dict[int, dict[str, float]], config: TargetConfig) -> pd.DataFrame:
    regime_idx = regimes.set_index("date").sort_index()
    mask_idx = universe_mask.set_index(["date", "ticker"])
    signals_wide = signals.set_index(["date", "ticker", "signal_name"])["value_z"].unstack("signal_name")
    dates = signals_wide.index.get_level_values(0).unique()
    rows = []
    for d in dates:
        if d not in regime_idx.index or d not in mask_idx.index.get_level_values(0):
            continue
        reg_row = regime_idx.loc[d]
        if any(c.startswith("p_state") for c in regime_idx.columns):
            prob_cols = [c for c in regime_idx.columns if c.startswith("p_state")]
            probs = reg_row[prob_cols].to_numpy()
            w = {}
            for r_id, p in enumerate(probs):
                if r_id in weights_by_regime:
                    for k, v in weights_by_regime[r_id].items():
                        w[k] = w.get(k, 0.0) + p * v
        else:
            regime = int(reg_row["regime_state"])
            w = weights_by_regime.get(regime, {})
        if not w:
            continue
        sig_day = signals_wide.xs(d, level=0)
        mask_day = mask_idx.xs(d, level=0)
        sig_day = sig_day.join(mask_day[["in_universe"]], how="inner")
        sig_day = sig_day[sig_day["in_universe"]]
        sig_day = sig_day.drop(columns=["in_universe"])
        if sig_day.empty:
            continue
        scores = sig_day.dot(pd.Series(w))
        scores = scores.dropna()
        if scores.empty:
            continue
        n = len(scores)
        bucket = max(1, math.floor(n * config.long_short_decile))
        ranks = scores.rank(method="first", ascending=False)
        longs = scores[ranks <= bucket]
        shorts = scores[ranks > n - bucket]
        if longs.empty or shorts.empty:
            continue
        long_weight = config.gross_leverage / 2 / len(longs)
        short_weight = -config.gross_leverage / 2 / len(shorts)
        long_weight = min(long_weight, config.max_weight)
        short_weight = max(short_weight, -config.max_weight)
        for t, _ in longs.items():
            rows.append((d, t, long_weight))
        for t, _ in shorts.items():
            rows.append((d, t, short_weight))
    targets = pd.DataFrame(rows, columns=["date", "ticker", "target_weight"])
    if targets.empty:
        return targets
    grouped = targets.groupby("date")
    balanced = []
    for dt, grp in grouped:
        gross = grp["target_weight"].abs().sum()
        if gross == 0:
            continue
        scale = min(1.0, config.gross_leverage / gross)
        g = grp.copy()
        g["target_weight"] *= scale
        g.loc[g["target_weight"] > config.max_weight, "target_weight"] = config.max_weight
        g.loc[g["target_weight"] < -config.max_weight, "target_weight"] = -config.max_weight
        pos = g[g["target_weight"] > 0]["target_weight"].sum()
        neg = g[g["target_weight"] < 0]["target_weight"].sum()
        adj = min(pos, -neg) if pos > 0 and neg < 0 else 0
        if adj > 0:
            g.loc[g["target_weight"] > 0, "target_weight"] *= adj / pos
            g.loc[g["target_weight"] < 0, "target_weight"] *= adj / -neg
        balanced.append(g)
    return pd.concat(balanced).reset_index(drop=True)
