"""
Advanced Risk Metrics and Trade Analysis Module
Day 5-6: Enhanced performance evaluation
"""

import pandas as pd
import numpy as np

class AdvancedMetrics:
    """
    Calculate advanced risk-adjusted metrics and trade statistics
    
    Financial Concepts:
    - Sortino Ratio: Focuses on downside deviation (better than Sharpe for asymmetric returns)
    - Calmar Ratio: Return / Max Drawdown (measures return per unit of worst-case loss)
    - Win Rate: Percentage of profitable trades
    - Profit Factor: Gross Profit / Gross Loss
    - Average Win/Loss: Trade quality metrics
    """
    
    def __init__(self, initial_capital=100000):
        self.initial_capital = initial_capital
        self.risk_free_rate = 0.02  # 2% annual risk-free rate
    
    def calculate_sortino_ratio(self, returns):
        """
        Sortino Ratio: Risk-adjusted return using downside deviation
        
        Better than Sharpe because it only penalizes downside volatility,
        not upside volatility (which investors actually want)
        
        Formula: (Mean Return - Risk Free Rate) / Downside Deviation
        """
        excess_returns = returns - (self.risk_free_rate / 252)
        downside_returns = returns[returns < 0]
        
        if len(downside_returns) == 0:
            return np.inf
        
        downside_std = downside_returns.std()
        
        if downside_std == 0:
            return 0
        
        sortino = (excess_returns.mean() / downside_std) * np.sqrt(252)
        return round(sortino, 2)
    
    def calculate_calmar_ratio(self, returns, portfolio_values):
        """
        Calmar Ratio: CAGR / Maximum Drawdown
        
        Shows return per unit of worst-case loss
        Higher is better (more return for drawdown risk taken)
        """
        # Calculate CAGR
        n_years = len(portfolio_values) / 252
        cagr = ((portfolio_values.iloc[-1] / self.initial_capital) ** (1/n_years)) - 1
        
        # Calculate Max Drawdown
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = abs(drawdown.min())
        
        if max_drawdown == 0:
            return np.inf
        
        calmar = cagr / max_drawdown
        return round(calmar, 2)
    
    def analyze_trades(self, signals_df, signal_column):
        """
        Analyze individual trades to calculate win rate and profit factor
        
        Returns dictionary with:
        - Number of trades
        - Win rate (%)
        - Average win/loss
        - Profit factor
        - Best/Worst trade
        """
        df = signals_df.copy()
        
        # Detect trade entries and exits
        trades = []
        in_position = False
        entry_price = 0
        entry_date = None
        
        for i in range(len(df)):
            signal = df[signal_column].iloc[i]
            current_price = df['Close'].iloc[i]
            current_date = df.index[i]
            
            # Entry signal
            if signal == 1 and not in_position:
                in_position = True
                entry_price = current_price
                entry_date = current_date
            
            # Exit signal
            elif signal == -1 and in_position:
                exit_price = current_price
                pnl = (exit_price - entry_price) / entry_price * 100
                
                trades.append({
                    'Entry Date': entry_date,
                    'Exit Date': current_date,
                    'Entry Price': entry_price,
                    'Exit Price': exit_price,
                    'Return (%)': pnl,
                    'Holding Period (days)': (current_date - entry_date).days
                })
                
                in_position = False
        
        if len(trades) == 0:
            return {
                'Number of Trades': 0,
                'Win Rate (%)': 0,
                'Average Win (%)': 0,
                'Average Loss (%)': 0,
                'Profit Factor': 0,
                'Best Trade (%)': 0,
                'Worst Trade (%)': 0,
                'Avg Holding Period (days)': 0
            }
        
        trades_df = pd.DataFrame(trades)
        
        # Calculate metrics
        winning_trades = trades_df[trades_df['Return (%)'] > 0]
        losing_trades = trades_df[trades_df['Return (%)'] < 0]
        
        num_trades = len(trades_df)
        win_rate = (len(winning_trades) / num_trades * 100) if num_trades > 0 else 0
        
        avg_win = winning_trades['Return (%)'].mean() if len(winning_trades) > 0 else 0
        avg_loss = losing_trades['Return (%)'].mean() if len(losing_trades) > 0 else 0
        
        total_wins = winning_trades['Return (%)'].sum() if len(winning_trades) > 0 else 0
        total_losses = abs(losing_trades['Return (%)'].sum()) if len(losing_trades) > 0 else 0
        profit_factor = total_wins / total_losses if total_losses > 0 else np.inf
        
        return {
            'Number of Trades': num_trades,
            'Win Rate (%)': round(win_rate, 2),
            'Average Win (%)': round(avg_win, 2),
            'Average Loss (%)': round(avg_loss, 2),
            'Profit Factor': round(profit_factor, 2),
            'Best Trade (%)': round(trades_df['Return (%)'].max(), 2),
            'Worst Trade (%)': round(trades_df['Return (%)'].min(), 2),
            'Avg Holding Period (days)': round(trades_df['Holding Period (days)'].mean(), 1),
            'trades_dataframe': trades_df
        }
    
    def calculate_monthly_returns(self, portfolio_values):
        """
        Calculate monthly returns for heatmap visualization
        
        Returns DataFrame with years as index and months as columns
        """
        returns_df = pd.DataFrame({
            'Portfolio_Value': portfolio_values
        })
        
        returns_df['Monthly_Return'] = returns_df['Portfolio_Value'].pct_change()
        returns_df['Year'] = returns_df.index.year
        returns_df['Month'] = returns_df.index.month
        
        # Get monthly returns (last day of each month)
        monthly = returns_df.groupby(['Year', 'Month'])['Monthly_Return'].sum() * 100
        
        # Pivot to create heatmap format
        monthly_pivot = monthly.reset_index().pivot(index='Year', columns='Month', values='Monthly_Return')
        monthly_pivot.columns = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        return monthly_pivot
    
    def calculate_all_metrics(self, portfolio_values, returns, signals_df, signal_column):
        """
        Calculate all advanced metrics in one call
        """
        sortino = self.calculate_sortino_ratio(returns)
        calmar = self.calculate_calmar_ratio(returns, portfolio_values)
        trade_stats = self.analyze_trades(signals_df, signal_column)
        
        return {
            'Sortino Ratio': sortino,
            'Calmar Ratio': calmar,
            **{k: v for k, v in trade_stats.items() if k != 'trades_dataframe'}
        }, trade_stats.get('trades_dataframe', pd.DataFrame())


def test_advanced_metrics():
    """
    Test function for advanced metrics
    """
    print("=" * 60)
    print("🧪 TESTING ADVANCED METRICS MODULE")
    print("=" * 60)
    
    # Create sample data
    from backtester_core import TradingBacktester
    from datetime import datetime, timedelta
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*2)
    
    bt = TradingBacktester(
        ticker="AAPL",
        start_date=start_date.strftime('%Y-%m-%d'),
        end_date=end_date.strftime('%Y-%m-%d'),
        initial_capital=100000
    )
    
    # Test MA strategy
    ma_data = bt.calculate_moving_average_signals(50, 200)
    ma_results = bt.backtest_strategy(ma_data, 'MA_Signal', 0.95)
    
    # Calculate advanced metrics
    adv_metrics = AdvancedMetrics(initial_capital=100000)
    metrics, trades_df = adv_metrics.calculate_all_metrics(
        ma_results['Portfolio_Value'],
        ma_results['Strategy_Returns'],
        ma_results,
        'MA_Signal'
    )
    
    print("\n📊 Advanced Metrics Results:")
    for metric, value in metrics.items():
        print(f"  • {metric}: {value}")
    
    print("\n📈 Trade Analysis:")
    if not trades_df.empty:
        print(f"  • Total Trades: {len(trades_df)}")
        print(f"  • Winning Trades: {len(trades_df[trades_df['Return (%)'] > 0])}")
        print(f"  • Losing Trades: {len(trades_df[trades_df['Return (%)'] < 0])}")
        print("\n  First 3 trades:")
        print(trades_df.head(3).to_string())
    
    print("\n" + "=" * 60)
    print("✅ ADVANCED METRICS TEST COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    test_advanced_metrics()