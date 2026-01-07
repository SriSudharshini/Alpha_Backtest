"""
Monte Carlo Simulation Module
Day 7: Statistical validation of trading strategies

Financial Concepts:
- Monte Carlo Simulation: Statistical technique using repeated random sampling
- Confidence Intervals: Range of values likely to contain true strategy performance
- Statistical Significance: Probability that results aren't due to luck
- Robustness Testing: Validating strategy across different scenarios
"""

import numpy as np
import pandas as pd
from backtester_core import TradingBacktester
import warnings
warnings.filterwarnings('ignore')


class MonteCarloSimulator:
    """
    Run Monte Carlo simulations to test strategy robustness
    
    Why this matters for interviews:
    - Shows you understand statistical validation
    - Separates lucky backtests from robust strategies
    - Demonstrates quantitative rigor
    """
    
    def __init__(self, ticker, start_date, end_date, initial_capital=100000):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
    
    def run_simulation(self, strategy_type='MA', n_simulations=1000, 
                       ma_short=50, ma_long=200, 
                       rsi_period=14, rsi_oversold=30, rsi_overbought=70,
                       position_size=0.95):
        """
        Run Monte Carlo simulation by randomizing entry/exit timing
        
        Method: Bootstrap resampling of trading days
        - Randomly shuffle price sequences
        - Re-run strategy on shuffled data
        - Collect distribution of outcomes
        
        Args:
            strategy_type: 'MA' or 'RSI'
            n_simulations: Number of simulations to run
            Other args: Strategy parameters
        
        Returns:
            Dictionary with simulation results
        """
        print(f"\n🎲 Running {n_simulations} Monte Carlo simulations...")
        print(f"Strategy: {strategy_type}")
        
        # Initialize backtester
        bt = TradingBacktester(
            ticker=self.ticker,
            start_date=self.start_date,
            end_date=self.end_date,
            initial_capital=self.initial_capital
        )
        
        # Store results
        final_values = []
        total_returns = []
        sharpe_ratios = []
        max_drawdowns = []
        
        # Run simulations
        for i in range(n_simulations):
            if i % 100 == 0:
                print(f"  Progress: {i}/{n_simulations} simulations complete...")
            
            try:
                # Create randomized data by bootstrapping
                # This preserves price structure but randomizes sequence
                data_shuffled = bt.data.copy()
                
                # Bootstrap: Sample with replacement
                n_samples = len(data_shuffled)
                random_indices = np.random.choice(n_samples, size=n_samples, replace=True)
                data_shuffled = data_shuffled.iloc[random_indices].reset_index(drop=True)
                
                # Temporarily replace backtester data
                original_data = bt.data.copy()
                bt.data = data_shuffled
                
                # Run strategy
                if strategy_type == 'MA':
                    signals = bt.calculate_moving_average_signals(ma_short, ma_long)
                    results = bt.backtest_strategy(signals, 'MA_Signal', position_size)
                else:  # RSI
                    signals = bt.calculate_rsi_signals(rsi_period, rsi_oversold, rsi_overbought)
                    results = bt.backtest_strategy(signals, 'RSI_Signal', position_size)
                
                # Calculate metrics
                final_value = results['Portfolio_Value'].iloc[-1]
                total_return = (final_value / self.initial_capital - 1) * 100
                
                # Calculate Sharpe
                returns = results['Strategy_Returns']
                if returns.std() != 0:
                    sharpe = (returns.mean() / returns.std()) * np.sqrt(252)
                else:
                    sharpe = 0
                
                # Calculate Max Drawdown
                cumulative = (1 + returns).cumprod()
                running_max = cumulative.expanding().max()
                drawdown = (cumulative - running_max) / running_max
                max_dd = drawdown.min() * 100
                
                # Store results
                final_values.append(final_value)
                total_returns.append(total_return)
                sharpe_ratios.append(sharpe)
                max_drawdowns.append(max_dd)
                
                # Restore original data
                bt.data = original_data
                
            except Exception as e:
                # Skip failed simulations
                continue
        
        print(f"✅ Completed {len(final_values)} successful simulations\n")
        
        # Calculate statistics
        results = {
            'final_values': final_values,
            'total_returns': total_returns,
            'sharpe_ratios': sharpe_ratios,
            'max_drawdowns': max_drawdowns,
            'mean_return': np.mean(total_returns),
            'median_return': np.median(total_returns),
            'std_return': np.std(total_returns),
            'min_return': np.min(total_returns),
            'max_return': np.max(total_returns),
            'percentile_5': np.percentile(total_returns, 5),
            'percentile_25': np.percentile(total_returns, 25),
            'percentile_75': np.percentile(total_returns, 75),
            'percentile_95': np.percentile(total_returns, 95),
            'prob_positive': (np.array(total_returns) > 0).sum() / len(total_returns) * 100,
            'prob_beat_market': None  # Will be set when compared to buy-and-hold
        }
        
        return results
    
    def compare_to_benchmark(self, simulation_results, benchmark_return):
        """
        Calculate probability of beating benchmark
        
        This is the key metric that impresses interviewers:
        "My strategy has a 78% probability of outperforming buy-and-hold"
        """
        returns = simulation_results['total_returns']
        prob_beat = (np.array(returns) > benchmark_return).sum() / len(returns) * 100
        simulation_results['prob_beat_market'] = prob_beat
        return simulation_results
    
    def print_summary(self, results, strategy_name="Strategy"):
        """
        Print Monte Carlo summary statistics
        """
        print("=" * 60)
        print(f"📊 MONTE CARLO SIMULATION SUMMARY - {strategy_name}")
        print("=" * 60)
        print(f"\n📈 Return Distribution:")
        print(f"  • Mean Return: {results['mean_return']:.2f}%")
        print(f"  • Median Return: {results['median_return']:.2f}%")
        print(f"  • Std Deviation: {results['std_return']:.2f}%")
        print(f"  • Min Return: {results['min_return']:.2f}%")
        print(f"  • Max Return: {results['max_return']:.2f}%")
        
        print(f"\n🎯 Confidence Intervals:")
        print(f"  • 5th Percentile: {results['percentile_5']:.2f}%")
        print(f"  • 25th Percentile: {results['percentile_25']:.2f}%")
        print(f"  • 75th Percentile: {results['percentile_75']:.2f}%")
        print(f"  • 95th Percentile: {results['percentile_95']:.2f}%")
        
        print(f"\n✅ Probabilities:")
        print(f"  • Probability of Positive Return: {results['prob_positive']:.1f}%")
        if results['prob_beat_market'] is not None:
            print(f"  • Probability of Beating Market: {results['prob_beat_market']:.1f}%")
        
        print("\n" + "=" * 60)


def test_monte_carlo():
    """
    Test Monte Carlo simulation
    """
    from datetime import datetime, timedelta
    
    print("=" * 60)
    print("🎲 TESTING MONTE CARLO SIMULATION")
    print("=" * 60)
    
    # Setup
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*2)
    
    # Initialize simulator
    mc = MonteCarloSimulator(
        ticker="AAPL",
        start_date=start_date.strftime('%Y-%m-%d'),
        end_date=end_date.strftime('%Y-%m-%d'),
        initial_capital=100000
    )
    
    # Run simulation (using fewer iterations for testing)
    results = mc.run_simulation(
        strategy_type='MA',
        n_simulations=100,  # Use 1000+ in production
        ma_short=50,
        ma_long=200,
        position_size=0.95
    )
    
    # Get benchmark return
    bt = TradingBacktester(
        ticker="AAPL",
        start_date=start_date.strftime('%Y-%m-%d'),
        end_date=end_date.strftime('%Y-%m-%d'),
        initial_capital=100000
    )
    bh_data = bt.calculate_buy_and_hold()
    bh_return = (bh_data['BH_Portfolio_Value'].iloc[-1] / 100000 - 1) * 100
    
    # Compare to benchmark
    results = mc.compare_to_benchmark(results, bh_return)
    
    # Print summary
    mc.print_summary(results, "Moving Average (50/200)")
    
    print(f"\n💡 Interpretation:")
    print(f"  If mean return > 0: Strategy is profitable on average")
    print(f"  If prob_positive > 50%: More likely to make than lose money")
    print(f"  If prob_beat_market > 50%: Strategy adds value vs passive investing")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    test_monte_carlo()