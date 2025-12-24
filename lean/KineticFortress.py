from AlgorithmImports import *
import io
import pandas as pd


class KineticFortress(QCAlgorithm):
    def Initialize(self):
        self.SetStartDate(2018, 1, 1)
        self.SetCash(1000000)
        self.SetBrokerageModel(BrokerageName.InteractiveBrokers, AccountType.Margin)
        self.SetSecurityInitializer(lambda s: s.SetSlippageModel(VolumeShareSlippageModel()) or s.SetFeeModel(ConstantFeeModel(0)))
        self.maxWeight = float(self.GetParameter("max_weight") or 0.02)
        self.grossCap = float(self.GetParameter("gross_leverage") or 1.0)
        self.rebalanceRule = (self.GetParameter("rebalance") or "weekly").lower()
        self.targetsTable = self._load_targets()
        tickers = set()
        for v in self.targetsTable.values():
            tickers.update(v.keys())
        for t in tickers:
            self.AddEquity(t, Resolution.Daily)
        self.spy = self.AddEquity("SPY", Resolution.Daily).Symbol
        if self.rebalanceRule == "daily":
            self.Schedule.On(self.DateRules.EveryDay(self.spy), self.TimeRules.AfterMarketOpen(self.spy, 5), self.Rebalance)
        else:
            self.Schedule.On(self.DateRules.Weekly(self.spy), self.TimeRules.AfterMarketOpen(self.spy, 5), self.Rebalance)
        self.lastWeights = {}

    def _load_targets(self):
        object_key = self.GetParameter("object_key")
        path = self.GetParameter("targets_path") or "../artifacts/targets.parquet"
        data = None
        if object_key:
            if self.ObjectStore.ContainsKey(object_key):
                data = self.ObjectStore.ReadBytes(object_key)
                df = pd.read_parquet(io.BytesIO(data))
            else:
                self.Error(f"missing object store key {object_key}")
                df = None
        else:
            df = pd.read_parquet(path)
        if df is None:
            return {}
        df["date"] = df["date"].dt.tz_localize(None)
        table = {}
        for d, grp in df.groupby("date"):
            table[d.date()] = {row["ticker"]: float(row["target_weight"]) for _, row in grp.iterrows()}
        return table

    def Rebalance(self):
        today = self.Time.date()
        if today not in self.targetsTable:
            return
        targets = self.targetsTable[today]
        gross = sum(abs(w) for w in targets.values())
        scale = min(1.0, self.grossCap / gross) if gross > 0 else 0
        current = {}
        for security in self.Portfolio.Values:
            if security.Invested:
                current[security.Symbol] = security.HoldingsValue / self.Portfolio.TotalPortfolioValue
        next_weights = {}
        for ticker, weight in targets.items():
            w = weight * scale
            w = min(max(-self.maxWeight, w), self.maxWeight)
            symbol = self.Symbol(ticker)
            if symbol not in self.Securities:
                continue
            next_weights[symbol] = w
            self.SetHoldings(symbol, w)
        for symbol in list(self.Portfolio.Keys):
            if symbol not in next_weights and self.Portfolio[symbol].Invested:
                self.Liquidate(symbol)
        turnover = 0.0
        for symbol, w in next_weights.items():
            prev = current.get(symbol, 0.0)
            turnover += abs(w - prev)
        self.Plot("Turnover", "gross", turnover)
