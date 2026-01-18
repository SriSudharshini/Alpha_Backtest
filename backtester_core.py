"""
Backtester Core (Simplified)
- Yahoo Finance data
- MA crossover + RSI mean reversion signals
- Vectorized long-only backtest with costs/slippage
- Basic metrics (Sharpe + MaxDD + CAGR etc.)
"""

import yfinance as yf
import pandas as pd
import numpy as np

TRADING_DAYS = 252


class TradingBacktester:
    def __init__(self, ticker, start_date, end_date, initial_capital=100000,
                 transaction_cost=0.001, slippage=0.0005):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = float(initial_capital)
        self.transaction_cost = float(transaction_cost)
        self.slippage = float(slippage)

        self.data = self._fetch_data()

    def _fetch_data(self) -> pd.DataFrame:
        df = yf.download(
            self.ticker,
            start=self.start_date,
            end=self.end_date,
            progress=False,
            auto_adjust=False
        )
        if df is None or df.empty:
            raise ValueError(f"No data found for ticker: {self.ticker}")
        df = df.dropna()
        return df

    # ---------------- Signals ----------------
    def calculate_moving_average_signals(self, short_window=50, long_window=200) -> pd.DataFrame:
        df = self.data.copy()
        df["MA_Short"] = df["Close"].rolling(short_window).mean()
        df["MA_Long"] = df["Close"].rolling(long_window).mean()

        # long-only position: 1 when short > long else 0
        df["Position"] = (df["MA_Short"] > df["MA_Long"]).astype(int)

        # For plotting "signals": buy when 0->1, sell when 1->0
        df["Trade_Signal"] = df["Position"].diff().fillna(0)  # +1 buy, -1 sell
        return df

    def calculate_rsi_signals(self, period=14, oversold=30, overbought=70) -> pd.DataFrame:
        df = self.data.copy()

        delta = df["Close"].diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)

        avg_gain = gain.rolling(period).mean()
        avg_loss = loss.rolling(period).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        df["RSI"] = 100 - (100 / (1 + rs))

        # long-only: enter if RSI < oversold, exit if RSI > overbought
        in_pos = False
        positions = []
        for rsi in df["RSI"].fillna(50):
            if (not in_pos) and (rsi < oversold):
                in_pos = True
            elif in_pos and (rsi > overbought):
                in_pos = False
            positions.append(1 if in_pos else 0)

        df["Position"] = positions
        df["Trade_Signal"] = pd.Series(positions, index=df.index).diff().fillna(0)  # +1 buy, -1 sell
        return df

    # ---------------- Backtest ----------------
    def backtest_strategy(self, signals_df: pd.DataFrame, position_col="Position") -> pd.DataFrame:
        df = signals_df.copy()

        df["Asset_Return"] = df["Close"].pct_change().fillna(0.0)

        pos = df[position_col].fillna(0).astype(float)
        pos_prev = pos.shift(1).fillna(0)

        # strategy return = yesterday position * today's asset return
        strat_ret = pos_prev * df["Asset_Return"]

        # cost/slippage applied on turnover days (entry/exit)
        turnover = (pos - pos_prev).abs()  # 1 on buy or sell
        cost = turnover * self.transaction_cost
        slip = turnover * self.slippage

        df["Strategy_Returns"] = strat_ret - cost - slip
        df["Portfolio_Value"] = self.initial_capital * (1 + df["Strategy_Returns"]).cumprod()

        return df

    def calculate_buy_and_hold(self) -> pd.DataFrame:
        df = self.data.copy()
        df["BH_Returns"] = df["Close"].pct_change().fillna(0.0)
        df["BH_Portfolio_Value"] = self.initial_capital * (1 + df["BH_Returns"]).cumprod()
        return df

    # ---------------- Metrics ----------------
    def calculate_metrics(self, portfolio_values: pd.Series, returns: pd.Series) -> dict:
        pv = portfolio_values.dropna()
        r = returns.dropna()

        total_return = (pv.iloc[-1] / pv.iloc[0]) - 1
        years = len(pv) / TRADING_DAYS
        cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0

        vol = r.std() * np.sqrt(TRADING_DAYS)

        # sharpe with 2% rf
        rf = 0.02
        excess = r - (rf / TRADING_DAYS)
        sharpe = (excess.mean() / r.std()) * np.sqrt(TRADING_DAYS) if r.std() != 0 else 0.0

        # max drawdown (on equity curve)
        peak = pv.cummax()
        dd = (pv / peak) - 1.0
        max_dd = dd.min()

        return {
            "Total Return (%)": round(total_return * 100, 2),
            "CAGR (%)": round(cagr * 100, 2),
            "Volatility (%)": round(vol * 100, 2),
            "Sharpe Ratio": round(float(sharpe), 2),
            "Max Drawdown (%)": round(float(max_dd) * 100, 2),
            "Final Value ($)": round(float(pv.iloc[-1]), 2),
        }
