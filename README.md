# Kinetic Fortress

(Still under dev, Alpha v0.1)

Regime-conditioned cross-sectional alpha engine with a deterministic research pipeline and Lean execution. Built for reproducibility, inspection, and operational clarity.

## System requirements

- Python 3.10+
- Poetry or pip
- Lean CLI (for backtests)

## Project layout

- config/ — YAML configs for universe, signals, regimes, backtest knobs
- research/ — offline pipeline modules and CLI entry
- lean/ — QuantConnect Lean algorithm
- tests/ — pytest suite (lookahead, universe as-of, targets, walk-forward)
- artifacts/ — generated outputs (gitignored)

## Data contract

- Required columns: date, ticker, open, high, low, close, volume
- Frequency: business-day preferred
- Survivorship: enforced via history and ADV gating in the universe builder

## Configuration map

| File                 | Purpose                                                                                    |
| -------------------- | ------------------------------------------------------------------------------------------ |
| config/universe.yaml | Price floor, ADV floor, ADV lookback, minimum history, optional base universe list         |
| config/signals.yaml  | Winsor limits, sector-neutral toggle                                                       |
| config/regime.yaml   | Model type (hmm/kmeans), state count, feature list, seed                                   |
| config/backtest.yaml | Rebalance cadence, gross cap, max weight, horizon, ridge alpha, abs weight cap, decile cut |

## How to run

Install dependencies

```
poetry install
# or
pip install -r requirements.txt
```

Build artifacts (synthetic data if --data omitted)

```
python -m research.run_pipeline --config config --out artifacts --start 2015-01-01 --end 2020-12-31
# with your own data
python -m research.run_pipeline --config config --out artifacts --data /path/to/prices.parquet
```

Run Lean backtest (Lean CLI)

```
lean backtest "KineticFortress" --parameters max_weight=0.02 gross_leverage=1.0 targets_path=../artifacts/targets.parquet
```

## Methodology (concise)

- Universe: price/ADV/history filters; as-of gating; parquet mask.
- Signals: momentum (12-1), 5d reversal, low-vol (63d), trend stability (200d), winsor + z-score, optional sector neutralization.
- Regimes: market vol/dispersion/correlation proxy/trend; HMM (diag cov) or KMeans; transition diagnostics.
- Weights: walk-forward folds; posterior-weighted ridge with abs-weight cap; regime-conditioned coefficients.
- Targets: probability-weighted composites; long/short deciles; max per-name; gross scaling; netting to market-neutral.
- Execution: Lean sets holdings to targets; IB brokerage model; volume-share slippage; constant fees; turnover plotted.

## Outputs

- artifacts/universe_mask.parquet
- artifacts/signals.parquet
- artifacts/regimes.parquet
- artifacts/weights_by_regime.json
- artifacts/targets.parquet
- artifacts/diagnostics/
  - ic.parquet, ic_decay.parquet, turnover.parquet
  - regime_diagnostics.json, summary.json
  - regimes_preview.parquet, targets_preview.parquet

## Testing

```
pytest
```

Coverage: no-lookahead signals, universe as-of gating, target net/gross rules, probability-weighted targets, walk-forward fold sanity.

## Tuning knobs

- Universe: price_min, adv_min, adv_lookback, min_history
- Signals: winsor_limits, sector_neutral
- Regimes: states, model, seed
- Training: train_years, val_months, ridge_alpha, abs_weight_cap, horizon_days
- Targets: gross_leverage, max_weight, long_short_decile
- Execution: Lean parameters max_weight, gross_leverage, rebalance cadence

## Troubleshooting

- Module import errors: run via `python -m research.run_pipeline ...` or set PYTHONPATH to repo root.
- HMM covariance issues: inputs are normalized and diag-cov; ensure regime features have variance with your data.
- Empty targets: verify universe membership and that weights exist for active regimes.

## Repro checklist

- Deterministic seeds in synthetic generator, regime model, ridge.
- Pure CLI workflow; artifacts regenerate from configs and data.
- Generated files live under artifacts/ (gitignored).

<!-- architecture-atlas-v5:start -->
## Architecture Atlas v5

These editable Mermaid diagrams mirror the [Notion architecture dossier](https://app.notion.com/p/3b467342e8c181d996fffc62b1d8d8d1?pvs=204).

### 1. Research anatomy

```mermaid
flowchart LR
  UNIV["As-of universe gate"] --> ADJ["Point-in-time data adjustment layer"] --> FEAT["Feature library<br>momentum, reversal, low-vol, trend, quality"]
  FEAT --> XSEC["Cross-sectional standardizer"]
  XSEC --> REGF["Regime feature builder"] --> REG["HMM / KMeans posterior state model"]
  XSEC --> FOLD["Walk-forward fold scheduler"] --> RIDGE["Regime-specific ridge ensemble"]
  REG --> COMB["Posterior-weighted prediction combiner"]
  RIDGE --> COMB
  COMB --> RANK["Rank + market/sector neutralization"] --> CAPS["Gross/net/risk caps"] --> TURN["Turnover optimizer"]
  TURN --> LEAN["QuantConnect Lean bridge"] --> FILL["Orders, fills, slippage and attribution"]
  FILL --> RUN[("Run manifest + fold/model/regime diagnostics")]
```

### 2. Walk-forward wiring

```mermaid
flowchart TB
  DATA["Versioned parquet + dated universe membership"] --> SPLIT["Define train, validation and evaluation windows"]
  SPLIT --> ASSERT{"Windows non-overlapping and all inputs as-of?"}
  ASSERT -->|no| FAIL["Reject fold"]
  ASSERT -->|yes| TRAINREG["Fit regime model on training history"] --> TRAINALPHA["Fit ridge models inside training fold"]
  TRAINALPHA --> PRED["Predict evaluation period without refit"]
  TRAINREG --> PRED
  PRED --> TARGET["Rank, neutralize, cap and scale targets"] --> CHECK["Assert gross/net/exposure constraints"] --> EXEC["Schedule Lean orders with turnover controls"]
  EXEC --> EVAL["Record fills, costs, attribution and regime state"] --> NEXT["Advance fold"] --> SPLIT
```

### 3. Runtime narrative

```mermaid
sequenceDiagram
  participant D as Point-in-time Data
  participant F as Features
  participant R as Regime Model
  participant A as Alpha Model
  participant T as Target Builder
  participant L as Lean Execution
  D->>F: dated universe, adjusted observations and as-of metadata
  F->>R: market/regime feature matrix
  F->>A: standardized cross-sectional signals
  A->>A: train only inside historical fold
  R-->>A: regime posterior weights
  A->>T: posterior-weighted expected alpha
  T->>T: rank, neutralize, cap and control turnover
  T->>L: daily targets and assumptions
  L-->>T: orders, fills, slippage and realized exposure
  L->>L: persist attribution, diagnostics and immutable run manifest
```

### 4. Reliability model

```mermaid
stateDiagram-v2
  [*] --> DATA_READY
  DATA_READY --> FOLD_TRAIN --> REGIME_FIT --> ALPHA_FIT --> PREDICT --> TARGETS --> EXECUTE --> EVALUATE --> ADVANCE_FOLD
  DATA_READY --> REJECTED: timestamp or universe violation
  TARGETS --> REJECTED: constraint failure
  ADVANCE_FOLD --> FOLD_TRAIN
```

<!-- architecture-atlas-v5:end -->
