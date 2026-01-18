"""
Advanced Metrics (Simplified)
- Sortino Ratio
- Calmar Ratio
- Trade log + win rate + profit factor
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


class AdvancedMetrics:
    def __init__(self, initial_capital=100000, risk_free_rate=0.02):
        self.initial_capital = float(initial_capital)
        self.risk_free_rate = float(risk_free_rate)

    def calculate_sortino_ratio(self, returns: pd.Series) -> float:
        r = returns.dropna()
        if len(r) < 2:
            return 0.0

        excess = r - (self.risk_free_rate / TRADING_DAYS)
        downside = excess[excess < 0]

        if len(downside) < 2:
            return float("inf")

        downside_std = downside.std()
        if downside_std == 0:
            return 0.0

        return round(float((excess.mean() / downside_std) * np.sqrt(TRADING_DAYS)), 2)

    def calculate_calmar_ratio(self, returns: pd.Series, portfolio_values: pd.Series) -> float:
        pv = portfolio_values.dropna()
        r = returns.dropna()
        if len(pv) < 2:
            return 0.0

        total_return = (pv.iloc[-1] / pv.iloc[0]) - 1
        years = len(pv) / TRADING_DAYS
        cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0

        # max drawdown on equity curve (better than using returns alone)
        peak = pv.cummax()
        dd = (pv / peak) - 1.0
        max_dd = abs(float(dd.min()))

        if max_dd == 0:
            return float("inf")

        return round(float(cagr / max_dd), 2)

    def analyze_trades(self, signals_df: pd.DataFrame, position_col="Position"):
        df = signals_df.copy()
        pos = df[position_col].fillna(0).astype(int)
        change = pos.diff().fillna(0)

        entries = df.index[change == 1].tolist()
        exits = df.index[change == -1].tolist()

        trades = []
        j = 0
        for entry in entries:
            while j < len(exits) and exits[j] <= entry:
                j += 1
            if j >= len(exits):
                break
            exit_ = exits[j]
            j += 1

            entry_px = float(df.loc[entry, "Close"])
            exit_px = float(df.loc[exit_, "Close"])
            ret = (exit_px / entry_px - 1) * 100

            trades.append({
                "Entry Date": entry,
                "Exit Date": exit_,
                "Entry Price": entry_px,
                "Exit Price": exit_px,
                "Return (%)": ret,
                "Holding Period (days)": (exit_ - entry).days if hasattr(exit_, "to_pydatetime") else None
            })

        if not trades:
            empty_stats = {
                "Number of Trades": 0,
                "Win Rate (%)": 0,
                "Average Win (%)": 0,
                "Average Loss (%)": 0,
                "Profit Factor": 0,
                "Best Trade (%)": 0,
                "Worst Trade (%)": 0,
                "Avg Holding Period (days)": 0
            }
            return empty_stats, pd.DataFrame()

        tdf = pd.DataFrame(trades)
        wins = tdf[tdf["Return (%)"] > 0]
        losses = tdf[tdf["Return (%)"] < 0]

        win_rate = (len(wins) / len(tdf)) * 100
        avg_win = wins["Return (%)"].mean() if len(wins) else 0.0
        avg_loss = losses["Return (%)"].mean() if len(losses) else 0.0

        gross_profit = wins["Return (%)"].sum() if len(wins) else 0.0
        gross_loss = abs(losses["Return (%)"].sum()) if len(losses) else 0.0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

        stats = {
            "Number of Trades": int(len(tdf)),
            "Win Rate (%)": round(float(win_rate), 2),
            "Average Win (%)": round(float(avg_win), 2),
            "Average Loss (%)": round(float(avg_loss), 2),
            "Profit Factor": round(float(profit_factor), 2) if np.isfinite(profit_factor) else float("inf"),
            "Best Trade (%)": round(float(tdf["Return (%)"].max()), 2),
            "Worst Trade (%)": round(float(tdf["Return (%)"].min()), 2),
            "Avg Holding Period (days)": round(float(tdf["Holding Period (days)"].mean()), 1) if "Holding Period (days)" in tdf else 0
        }

        return stats, tdf

    def calculate_all_metrics(self, portfolio_values, returns, signals_df, position_col="Position"):
        sortino = self.calculate_sortino_ratio(returns)
        calmar = self.calculate_calmar_ratio(returns, portfolio_values)
        trade_stats, trades_df = self.analyze_trades(signals_df, position_col)

        combined = {
            "Sortino Ratio": sortino,
            "Calmar Ratio": calmar,
            **trade_stats
        }
        return combined, trades_df
