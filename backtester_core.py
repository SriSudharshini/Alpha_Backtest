"""
Smart Trading Strategy Backtester - Core Engine
Day 1-2: Data fetching, strategy implementation, and basic backtesting
""" 

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class TradingBacktester:
    """
    Core backtesting engine with transaction costs and position sizing
    """
    
    def __init__(self, ticker, start_date, end_date, initial_capital=100000):
        """
        Initialize backtester with stock data
        
        Args:
            ticker: Stock symbol (e.g., 'AAPL', 'MSFT')
            start_date: Start date for backtesting (YYYY-MM-DD)
            end_date: End date for backtesting (YYYY-MM-DD)
            initial_capital: Starting portfolio value in dollars
        """
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        self.transaction_cost = 0.001  # 0.1% per trade
        self.slippage = 0.0005  # 0.05% slippage
        
        # Fetch data
        print(f"📊 Fetching data for {ticker}...")
        self.data = self._fetch_data()
        print(f"✅ Loaded {len(self.data)} trading days")
        
    def _fetch_data(self):
        """Fetch historical stock data from Yahoo Finance"""
        stock = yf.Ticker(self.ticker)
        data = stock.history(start=self.start_date, end=self.end_date)
        
        if data.empty:
            raise ValueError(f"No data found for {self.ticker}")
        
        return data
    
    def calculate_moving_average_signals(self, short_window=50, long_window=200):
        """
        Moving Average Crossover Strategy
        Buy when short MA crosses above long MA
        Sell when short MA crosses below long MA
        
        Financial Concepts: Trend Following, Golden Cross, Death Cross
        """
        df = self.data.copy()
        
        # Calculate moving averages
        df['MA_Short'] = df['Close'].rolling(window=short_window).mean()
        df['MA_Long'] = df['Close'].rolling(window=long_window).mean()
        
        # Generate signals
        df['MA_Signal'] = 0
        df.loc[df['MA_Short'] > df['MA_Long'], 'MA_Signal'] = 1  # Buy signal
        df.loc[df['MA_Short'] < df['MA_Long'], 'MA_Signal'] = -1  # Sell signal
        
        # Detect crossovers (actual trade triggers)
        df['MA_Position'] = df['MA_Signal'].diff()
        
        return df
    
    def calculate_rsi_signals(self, period=14, oversold=30, overbought=70):
        """
        RSI Mean Reversion Strategy
        Buy when RSI < oversold threshold (stock is oversold)
        Sell when RSI > overbought threshold (stock is overbought)
        
        Financial Concepts: Mean Reversion, Relative Strength Index, Momentum Oscillators
        """
        df = self.data.copy()
        
        # Calculate price changes
        delta = df['Close'].diff()
        
        # Separate gains and losses
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        # Calculate average gain and loss
        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()
        
        # Calculate RS and RSI
        rs = avg_gain / avg_loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Generate signals
        df['RSI_Signal'] = 0
        df.loc[df['RSI'] < oversold, 'RSI_Signal'] = 1  # Buy signal (oversold)
        df.loc[df['RSI'] > overbought, 'RSI_Signal'] = -1  # Sell signal (overbought)
        
        return df
    
    def backtest_strategy(self, signals_df, signal_column, position_size=1.0):
        """
        Execute backtest with transaction costs and position sizing
        
        Args:
            signals_df: DataFrame with signals
            signal_column: Column name containing signals
            position_size: Fraction of capital to use per trade (0.0-1.0)
        
        Financial Concepts: Position Sizing, Transaction Costs, Slippage
        """
        df = signals_df.copy()
        
        # Initialize tracking variables
        portfolio_value = self.initial_capital
        cash = self.initial_capital
        shares = 0
        portfolio_values = []
        
        for i in range(len(df)):
            current_price = df['Close'].iloc[i]
            signal = df[signal_column].iloc[i]
            
            # Buy signal
            if signal == 1 and shares == 0 and i > 0:
                # Calculate shares to buy
                invest_amount = cash * position_size
                # Apply slippage (buy at slightly higher price)
                effective_price = current_price * (1 + self.slippage)
                shares_to_buy = invest_amount / effective_price
                transaction_fee = invest_amount * self.transaction_cost
                
                shares = shares_to_buy
                cash = cash - invest_amount - transaction_fee
            
            # Sell signal
            elif signal == -1 and shares > 0:
                # Apply slippage (sell at slightly lower price)
                effective_price = current_price * (1 - self.slippage)
                sell_amount = shares * effective_price
                transaction_fee = sell_amount * self.transaction_cost
                
                cash = cash + sell_amount - transaction_fee
                shares = 0
            
            # Calculate current portfolio value
            portfolio_value = cash + (shares * current_price)
            portfolio_values.append(portfolio_value)
        
        df['Portfolio_Value'] = portfolio_values
        df['Strategy_Returns'] = df['Portfolio_Value'].pct_change()
        
        return df
    
    def calculate_buy_and_hold(self):
        """
        Calculate buy-and-hold benchmark performance
        
        Financial Concepts: Passive Investing, Benchmark Comparison
        """
        df = self.data.copy()
        
        # Buy at first available price
        first_price = df['Close'].iloc[0]
        shares = self.initial_capital / first_price
        
        # Calculate portfolio value over time
        df['BH_Portfolio_Value'] = shares * df['Close']
        df['BH_Returns'] = df['BH_Portfolio_Value'].pct_change()
        
        return df
    
    def calculate_metrics(self, portfolio_values, returns):
        """
        Calculate key performance metrics
        
        Financial Concepts: Sharpe Ratio, Maximum Drawdown, CAGR, Volatility
        """
        # Total Return
        total_return = (portfolio_values.iloc[-1] / self.initial_capital - 1) * 100
        
        # CAGR (Compound Annual Growth Rate)
        n_years = len(portfolio_values) / 252  # 252 trading days per year
        cagr = (((portfolio_values.iloc[-1] / self.initial_capital) ** (1/n_years)) - 1) * 100
        
        # Volatility (annualized)
        volatility = returns.std() * np.sqrt(252) * 100
        
        # Sharpe Ratio (assuming 2% risk-free rate)
        risk_free_rate = 0.02
        excess_returns = returns - (risk_free_rate / 252)
        sharpe_ratio = (excess_returns.mean() / returns.std()) * np.sqrt(252) if returns.std() != 0 else 0
        
        # Maximum Drawdown
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        return {
            'Total Return (%)': round(total_return, 2),
            'CAGR (%)': round(cagr, 2),
            'Volatility (%)': round(volatility, 2),
            'Sharpe Ratio': round(sharpe_ratio, 2),
            'Max Drawdown (%)': round(max_drawdown, 2),
            'Final Value ($)': round(portfolio_values.iloc[-1], 2)
        }


def test_backtester():
    """
    Test function to verify the backtester works correctly
    """
    print("=" * 60)
    print("🚀 TRADING BACKTESTER - INITIAL SETUP TEST")
    print("=" * 60)
    
    # Setup parameters
    ticker = "MSFT"
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*3)  # 3 years of data
    
    # Initialize backtester
    bt = TradingBacktester(
        ticker=ticker,
        start_date=start_date.strftime('%Y-%m-%d'),
        end_date=end_date.strftime('%Y-%m-%d'),
        initial_capital=100000
    )
    
    print("\n" + "=" * 60)
    print("📈 TESTING MOVING AVERAGE STRATEGY")
    print("=" * 60)
    
    # Test MA strategy
    ma_data = bt.calculate_moving_average_signals(short_window=50, long_window=200)
    ma_results = bt.backtest_strategy(ma_data, 'MA_Signal', position_size=0.95)
    ma_metrics = bt.calculate_metrics(ma_results['Portfolio_Value'], ma_results['Strategy_Returns'])
    
    print("\n📊 Moving Average Crossover Results:")
    for metric, value in ma_metrics.items():
        print(f"  • {metric}: {value}")
    
    print("\n" + "=" * 60)
    print("📉 TESTING RSI STRATEGY")
    print("=" * 60)
    
    # Test RSI strategy
    rsi_data = bt.calculate_rsi_signals(period=14, oversold=30, overbought=70)
    rsi_results = bt.backtest_strategy(rsi_data, 'RSI_Signal', position_size=0.95)
    rsi_metrics = bt.calculate_metrics(rsi_results['Portfolio_Value'], rsi_results['Strategy_Returns'])
    
    print("\n📊 RSI Mean Reversion Results:")
    for metric, value in rsi_metrics.items():
        print(f"  • {metric}: {value}")
    
    print("\n" + "=" * 60)
    print("🎯 TESTING BUY & HOLD BENCHMARK")
    print("=" * 60)
    
    # Test Buy & Hold
    bh_data = bt.calculate_buy_and_hold()
    bh_metrics = bt.calculate_metrics(bh_data['BH_Portfolio_Value'], bh_data['BH_Returns'])
    
    print("\n📊 Buy & Hold Results:")
    for metric, value in bh_metrics.items():
        print(f"  • {metric}: {value}")
    
    print("\n" + "=" * 60)
    print("✅ BACKTESTER CORE ENGINE TEST COMPLETE!")
    print("=" * 60)

# Run the test
if __name__ == "__main__":
    test_backtester()