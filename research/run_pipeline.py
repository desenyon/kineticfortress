from __future__ import annotations
import argparse
import json
import os
import yaml
import pandas as pd
from research.data_ingest import load_price_data
from research.universe import UniverseBuilder, UniverseConfig
from research.signals import compute_signals, SignalsConfig
from research.regime import build_regime_features, fit_regime_model, RegimeConfig, save_regimes
from research.walkforward import build_folds, WalkConfig
from research.fit_weights import fit_weights_by_regime, WeightConfig
from research.build_targets import build_targets, TargetConfig
from research.report import generate_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config", help="config directory")
    parser.add_argument("--out", default="artifacts", help="artifact output directory")
    parser.add_argument("--data", default=None, help="path to price data parquet/csv")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2020-12-31")
    return parser.parse_args()


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    universe_cfg_dict = load_yaml(os.path.join(args.config, "universe.yaml"))
    signals_cfg_dict = load_yaml(os.path.join(args.config, "signals.yaml"))
    regime_cfg_dict = load_yaml(os.path.join(args.config, "regime.yaml"))
    backtest_cfg = load_yaml(os.path.join(args.config, "backtest.yaml"))
    universe_cfg = UniverseConfig(**universe_cfg_dict)
    signals_cfg = SignalsConfig(tuple(signals_cfg_dict["winsor_limits"]), signals_cfg_dict.get("sector_neutral", False))
    regime_cfg = RegimeConfig(regime_cfg_dict["states"], regime_cfg_dict["regime_features"], regime_cfg_dict["model"], regime_cfg_dict["seed"])
    walk_cfg = WalkConfig(backtest_cfg["train_years"], backtest_cfg["val_months"])
    weight_cfg = WeightConfig(backtest_cfg["ridge_alpha"], backtest_cfg["abs_weight_cap"], backtest_cfg["horizon_days"])
    target_cfg = TargetConfig(backtest_cfg["gross_leverage"], backtest_cfg["max_weight"], backtest_cfg["long_short_decile"])
    prices = load_price_data(args.data, args.start, args.end)
    universe = UniverseBuilder(universe_cfg)
    mask = universe.build_mask(prices)
    universe.save(mask, os.path.join(args.out, "universe_mask.parquet"))
    signals = compute_signals(prices, mask, signals_cfg)
    signals.to_parquet(os.path.join(args.out, "signals.parquet"), index=False)
    features = build_regime_features(prices, mask)
    regimes, _ = fit_regime_model(features, regime_cfg)
    save_regimes(regimes, os.path.join(args.out, "regimes.parquet"))
    folds = build_folds(pd.DatetimeIndex(signals["date"].unique()), walk_cfg)
    weights_by_regime = fit_weights_by_regime(signals, prices, regimes, folds, weight_cfg)
    with open(os.path.join(args.out, "weights_by_regime.json"), "w", encoding="utf-8") as f:
        json.dump(weights_by_regime, f, indent=2)
    targets = build_targets(signals, regimes, mask, weights_by_regime, target_cfg)
    targets.to_parquet(os.path.join(args.out, "targets.parquet"), index=False)
    generate_report(prices, signals, regimes, targets, weight_cfg.horizon_days, os.path.join(args.out, "diagnostics"))


if __name__ == "__main__":
    main()
