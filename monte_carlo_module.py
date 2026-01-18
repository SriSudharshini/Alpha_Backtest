"""
Monte Carlo Module (Simplified)
Bootstrap daily strategy returns to estimate distribution of outcomes.
This is easy to explain and fast to run.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


class MonteCarloSimulator:
    def __init__(self, initial_capital=100000, seed=42):
        self.initial_capital = float(initial_capital)
        self.rng = np.random.default_rng(seed)

    def run_simulation(self, daily_returns: pd.Series, n_simulations=1000):
        r = daily_returns.dropna().values
        if len(r) < 30:
            raise ValueError("Not enough data points for Monte Carlo simulation.")

        n = len(r)
        total_returns = []

        for _ in range(n_simulations):
            sample = self.rng.choice(r, size=n, replace=True)
            equity = self.initial_capital * np.cumprod(1 + sample)
            total_ret = (equity[-1] / self.initial_capital - 1) * 100
            total_returns.append(float(total_ret))

        total_returns = np.array(total_returns)

        return {
            "total_returns": total_returns.tolist(),
            "mean_return": float(total_returns.mean()),
            "median_return": float(np.median(total_returns)),
            "std_return": float(total_returns.std()),
            "percentile_5": float(np.percentile(total_returns, 5)),
            "percentile_25": float(np.percentile(total_returns, 25)),
            "percentile_75": float(np.percentile(total_returns, 75)),
            "percentile_95": float(np.percentile(total_returns, 95)),
            "prob_positive": float((total_returns > 0).mean() * 100),
        }

    def compare_to_benchmark(self, simulation_results: dict, benchmark_total_return_pct: float):
        rets = np.array(simulation_results["total_returns"])
        simulation_results["prob_beat_market"] = float((rets > benchmark_total_return_pct).mean() * 100)
        return simulation_results
