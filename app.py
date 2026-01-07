"""
Smart Trading Strategy Backtester - Interactive Dashboard
Day 5-6: Enhanced with advanced metrics and trade analysis
"""
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from backtester_core import TradingBacktester
from advanced_metrics import AdvancedMetrics
from monte_carlo_module import MonteCarloSimulator

# Page configuration
st.set_page_config(
    page_title="Trading Strategy Backtester",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stMetric label {
        color: #262730 !important;
        font-weight: 600 !important;
        font-size: 14px !important;
    }
    .stMetric [data-testid="stMetricValue"] {
        color: #262730 !important;
        font-size: 28px !important;
        font-weight: 700 !important;
    }
    .stMetric [data-testid="stMetricDelta"] {
        color: #09ab3b !important;
        font-size: 16px !important;
    }
    div[data-testid="column"] {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.title("📈 Smart Trading Strategy Backtester")
st.markdown("**Compare algorithmic trading strategies with advanced risk-adjusted metrics**")

# Sidebar - Input Parameters
st.sidebar.header("⚙️ Configuration")

# Stock selection
st.sidebar.subheader("📊 Stock Selection")
ticker_input = st.sidebar.text_input(
    "Enter Stock Ticker",
    value="AAPL",
    help="Examples: AAPL, MSFT, GOOGL, ^NSEI (Nifty 50)"
)
ticker = ticker_input.upper()

# Date range
st.sidebar.subheader("📅 Date Range")
col1, col2 = st.sidebar.columns(2)
with col1:
    years_back = st.selectbox("Years of Data", [1, 2, 3, 5], index=2)

end_date = datetime.now()
start_date = end_date - timedelta(days=365*years_back)

# Initial capital
st.sidebar.subheader("💰 Capital")
initial_capital = st.sidebar.number_input(
    "Initial Capital ($)",
    min_value=1000,
    max_value=10000000,
    value=100000,
    step=10000
)

# Strategy parameters
st.sidebar.header("🎯 Strategy Parameters")

# Moving Average parameters
st.sidebar.subheader("Moving Average Strategy")
ma_short = st.sidebar.slider("Short MA Period", 10, 100, 50, 5)
ma_long = st.sidebar.slider("Long MA Period", 100, 300, 200, 10)

# RSI parameters
st.sidebar.subheader("RSI Strategy")
rsi_period = st.sidebar.slider("RSI Period", 7, 21, 14, 1)
rsi_oversold = st.sidebar.slider("Oversold Threshold", 20, 40, 30, 5)
rsi_overbought = st.sidebar.slider("Overbought Threshold", 60, 80, 70, 5)

# Position sizing
st.sidebar.subheader("Risk Management")
position_size = st.sidebar.slider(
    "Position Size (%)",
    50, 100, 95, 5,
    help="Percentage of capital to use per trade"
) / 100

# Monte Carlo settings
st.sidebar.subheader("🎲 Monte Carlo Simulation")
run_monte_carlo = st.sidebar.checkbox(
    "Enable Monte Carlo",
    value=False,
    help="Run statistical validation (takes 30-60 seconds)"
)

if run_monte_carlo:
    mc_simulations = st.sidebar.slider(
        "Number of Simulations",
        100, 2000, 500, 100,
        help="More simulations = better accuracy but slower"
    )

# Run backtest button
run_button = st.sidebar.button("🚀 Run Backtest", type="primary", use_container_width=True)

# Main content
if run_button:
    try:
        with st.spinner(f'📊 Fetching data for {ticker}...'):
            # Initialize backtester
            bt = TradingBacktester(
                ticker=ticker,
                start_date=start_date.strftime('%Y-%m-%d'),
                end_date=end_date.strftime('%Y-%m-%d'),
                initial_capital=initial_capital
            )
        
        st.success(f"✅ Loaded {len(bt.data)} trading days")
        
        # Run strategies
        with st.spinner('⚙️ Running backtests...'):
            # Moving Average Strategy
            ma_data = bt.calculate_moving_average_signals(short_window=ma_short, long_window=ma_long)
            ma_results = bt.backtest_strategy(ma_data, 'MA_Signal', position_size=position_size)
            ma_metrics = bt.calculate_metrics(ma_results['Portfolio_Value'], ma_results['Strategy_Returns'])
            
            # RSI Strategy
            rsi_data = bt.calculate_rsi_signals(period=rsi_period, oversold=rsi_oversold, overbought=rsi_overbought)
            rsi_results = bt.backtest_strategy(rsi_data, 'RSI_Signal', position_size=position_size)
            rsi_metrics = bt.calculate_metrics(rsi_results['Portfolio_Value'], rsi_results['Strategy_Returns'])
            
            # Buy & Hold
            bh_data = bt.calculate_buy_and_hold()
            bh_metrics = bt.calculate_metrics(bh_data['BH_Portfolio_Value'], bh_data['BH_Returns'])
            
            # ===== DAY 5-6: CALCULATE ADVANCED METRICS =====
            adv_metrics = AdvancedMetrics(initial_capital=initial_capital)
            
            ma_advanced, ma_trades = adv_metrics.calculate_all_metrics(
                ma_results['Portfolio_Value'],
                ma_results['Strategy_Returns'],
                ma_results,
                'MA_Signal'
            )
            
            rsi_advanced, rsi_trades = adv_metrics.calculate_all_metrics(
                rsi_results['Portfolio_Value'],
                rsi_results['Strategy_Returns'],
                rsi_results,
                'RSI_Signal'
            )
            
            # For Buy & Hold (no trades to analyze)
            bh_sortino = adv_metrics.calculate_sortino_ratio(bh_data['BH_Returns'])
            bh_calmar = adv_metrics.calculate_calmar_ratio(bh_data['BH_Returns'], bh_data['BH_Portfolio_Value'])
        
        st.success("✅ Backtest complete!")
        
        # === PERFORMANCE COMPARISON TABLE (ENHANCED) ===
        st.header("📊 Strategy Performance Comparison")
        
        # Create enhanced comparison dataframe with advanced metrics
        metrics_df = pd.DataFrame({
            'Moving Average': [
                f"{ma_metrics['Total Return (%)']}%",
                f"{ma_metrics['CAGR (%)']}%",
                f"{ma_metrics['Volatility (%)']}%",
                ma_metrics['Sharpe Ratio'],
                ma_advanced['Sortino Ratio'],
                ma_advanced['Calmar Ratio'],
                f"{ma_metrics['Max Drawdown (%)']}%",
                f"{ma_advanced['Win Rate (%)']}%",
                ma_advanced['Profit Factor'],
                ma_advanced['Number of Trades'],
                f"${ma_metrics['Final Value ($)']:,.2f}"
            ],
            'RSI Mean Reversion': [
                f"{rsi_metrics['Total Return (%)']}%",
                f"{rsi_metrics['CAGR (%)']}%",
                f"{rsi_metrics['Volatility (%)']}%",
                rsi_metrics['Sharpe Ratio'],
                rsi_advanced['Sortino Ratio'],
                rsi_advanced['Calmar Ratio'],
                f"{rsi_metrics['Max Drawdown (%)']}%",
                f"{rsi_advanced['Win Rate (%)']}%",
                rsi_advanced['Profit Factor'],
                rsi_advanced['Number of Trades'],
                f"${rsi_metrics['Final Value ($)']:,.2f}"
            ],
            'Buy & Hold': [
                f"{bh_metrics['Total Return (%)']}%",
                f"{bh_metrics['CAGR (%)']}%",
                f"{bh_metrics['Volatility (%)']}%",
                bh_metrics['Sharpe Ratio'],
                bh_sortino,
                bh_calmar,
                f"{bh_metrics['Max Drawdown (%)']}%",
                'N/A',
                'N/A',
                '1',
                f"${bh_metrics['Final Value ($)']:,.2f}"
            ]
        }, index=[
            '📈 Total Return',
            '📊 CAGR',
            '📉 Volatility',
            '⚡ Sharpe Ratio',
            '🎯 Sortino Ratio',
            '🏆 Calmar Ratio',
            '📉 Max Drawdown',
            '✅ Win Rate',
            '💰 Profit Factor',
            '🔄 # of Trades',
            '💵 Final Value'
        ])
        
        st.dataframe(metrics_df, use_container_width=True)
        
        # Metric explanations expander
        with st.expander("ℹ️ Click to understand these metrics"):
            st.markdown("""
            **Basic Metrics:**
            - **Total Return**: Overall percentage gain/loss
            - **CAGR**: Compound Annual Growth Rate (annualized return)
            - **Volatility**: Standard deviation of returns (risk measure)
            - **Sharpe Ratio**: Risk-adjusted return (higher is better, >1.0 is good)
            
            **Advanced Metrics (Day 5-6):**
            - **Sortino Ratio**: Like Sharpe, but only penalizes downside volatility (>2.0 is excellent)
            - **Calmar Ratio**: Return per unit of max drawdown (>3.0 is excellent)
            - **Win Rate**: Percentage of profitable trades (>50% is good)
            - **Profit Factor**: Total profits / Total losses (>1.5 is profitable)
            - **Max Drawdown**: Worst peak-to-trough decline (lower is better)
            """)
        
        # === KEY METRICS CARDS ===
        st.header("🎯 Key Metrics Dashboard")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("### 📊 Moving Average")
            st.metric(
                label="Final Portfolio Value",
                value=f"${ma_metrics['Final Value ($)']:,.0f}",
                delta=f"{ma_metrics['Total Return (%)']}%"
            )
            st.metric(
                label="Sharpe Ratio",
                value=f"{ma_metrics['Sharpe Ratio']}"
            )
            st.metric(
                label="Sortino Ratio",
                value=f"{ma_advanced['Sortino Ratio']}"
            )
            st.metric(
                label="Win Rate",
                value=f"{ma_advanced['Win Rate (%)']}%"
            )

        with col2:
            st.markdown("### 🎯 RSI Strategy")
            st.metric(
                label="Final Portfolio Value",
                value=f"${rsi_metrics['Final Value ($)']:,.0f}",
                delta=f"{rsi_metrics['Total Return (%)']}%"
            )
            st.metric(
                label="Sharpe Ratio",
                value=f"{rsi_metrics['Sharpe Ratio']}"
            )
            st.metric(
                label="Sortino Ratio",
                value=f"{rsi_advanced['Sortino Ratio']}"
            )
            st.metric(
                label="Win Rate",
                value=f"{rsi_advanced['Win Rate (%)']}%"
            )

        with col3:
            st.markdown("### 💰 Buy & Hold")
            st.metric(
                label="Final Portfolio Value",
                value=f"${bh_metrics['Final Value ($)']:,.0f}",
                delta=f"{bh_metrics['Total Return (%)']}%"
            )
            st.metric(
                label="Sharpe Ratio",
                value=f"{bh_metrics['Sharpe Ratio']}"
            )
            st.metric(
                label="Sortino Ratio",
                value=f"{bh_sortino}"
            )
            st.metric(
                label="Calmar Ratio",
                value=f"{bh_calmar}"
            )

        
        # === PORTFOLIO VALUE CHART ===
        st.header("📈 Portfolio Value Over Time")
        
        fig = go.Figure()
        
        # Add portfolio value lines
        fig.add_trace(go.Scatter(
            x=ma_results.index,
            y=ma_results['Portfolio_Value'],
            name=f'MA ({ma_short}/{ma_long})',
            line=dict(color='#2E86DE', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=rsi_results.index,
            y=rsi_results['Portfolio_Value'],
            name=f'RSI ({rsi_period})',
            line=dict(color='#F39C12', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=bh_data.index,
            y=bh_data['BH_Portfolio_Value'],
            name='Buy & Hold',
            line=dict(color='#27AE60', width=2, dash='dash')
        ))
        
        # Add initial capital line
        fig.add_hline(
            y=initial_capital,
            line_dash="dot",
            line_color="gray",
            annotation_text="Initial Capital",
            annotation_position="right"
        )
        
        fig.update_layout(
            title=f"{ticker} - Strategy Performance Comparison",
            xaxis_title="Date",
            yaxis_title="Portfolio Value ($)",
            hovermode='x unified',
            height=500,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # === TRADE ANALYSIS (NEW DAY 5-6 FEATURE) ===
        st.header("📋 Trade Analysis & Performance")
        
        tab1, tab2 = st.tabs(["📊 Moving Average Trades", "🎯 RSI Trades"])
        
        with tab1:
            if not ma_trades.empty:
                st.subheader(f"Trade Summary: {len(ma_trades)} Total Trades")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Win Rate", f"{ma_advanced['Win Rate (%)']}%")
                with col2:
                    st.metric("Profit Factor", f"{ma_advanced['Profit Factor']}")
                with col3:
                    st.metric("Best Trade", f"{ma_advanced['Best Trade (%)']}%", delta="High")
                with col4:
                    st.metric("Worst Trade", f"{ma_advanced['Worst Trade (%)']}%", delta="Low")
                
                st.subheader("📜 Complete Trade Log")
                # Format trades dataframe for display
                display_trades = ma_trades.copy()
                display_trades['Entry Price'] = display_trades['Entry Price'].apply(lambda x: f"${x:.2f}")
                display_trades['Exit Price'] = display_trades['Exit Price'].apply(lambda x: f"${x:.2f}")
                display_trades['Return (%)'] = display_trades['Return (%)'].apply(lambda x: f"{x:.2f}%")
                
                st.dataframe(display_trades, use_container_width=True, height=300)
                
                # Trade return distribution histogram
                fig_dist = go.Figure()
                fig_dist.add_trace(go.Histogram(
                    x=ma_trades['Return (%)'],
                    nbinsx=20,
                    name='Trade Returns',
                    marker_color='#2E86DE'
                ))
                fig_dist.update_layout(
                    title="Trade Return Distribution",
                    xaxis_title="Return (%)",
                    yaxis_title="Number of Trades",
                    height=300
                )
                st.plotly_chart(fig_dist, use_container_width=True)
                
                st.info(f"💡 **Average holding period**: {ma_advanced['Avg Holding Period (days)']} days")
            else:
                st.warning("⚠️ No trades executed for Moving Average strategy in this period")
        
        with tab2:
            if not rsi_trades.empty:
                st.subheader(f"Trade Summary: {len(rsi_trades)} Total Trades")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Win Rate", f"{rsi_advanced['Win Rate (%)']}%")
                with col2:
                    st.metric("Profit Factor", f"{rsi_advanced['Profit Factor']}")
                with col3:
                    st.metric("Best Trade", f"{rsi_advanced['Best Trade (%)']}%", delta="High")
                with col4:
                    st.metric("Worst Trade", f"{rsi_advanced['Worst Trade (%)']}%", delta="Low")
                
                st.subheader("📜 Complete Trade Log")
                # Format trades dataframe for display
                display_trades = rsi_trades.copy()
                display_trades['Entry Price'] = display_trades['Entry Price'].apply(lambda x: f"${x:.2f}")
                display_trades['Exit Price'] = display_trades['Exit Price'].apply(lambda x: f"${x:.2f}")
                display_trades['Return (%)'] = display_trades['Return (%)'].apply(lambda x: f"{x:.2f}%")
                
                st.dataframe(display_trades, use_container_width=True, height=300)
                
                # Trade return distribution histogram
                fig_dist = go.Figure()
                fig_dist.add_trace(go.Histogram(
                    x=rsi_trades['Return (%)'],
                    nbinsx=20,
                    name='Trade Returns',
                    marker_color='#F39C12'
                ))
                fig_dist.update_layout(
                    title="Trade Return Distribution",
                    xaxis_title="Return (%)",
                    yaxis_title="Number of Trades",
                    height=300
                )
                st.plotly_chart(fig_dist, use_container_width=True)
                
                st.info(f"💡 **Average holding period**: {rsi_advanced['Avg Holding Period (days)']} days")
            else:
                st.warning("⚠️ No trades executed for RSI strategy in this period")
        
        # === BUY/SELL SIGNALS CHART ===
        st.header("🎯 Trading Signals & Price Action")
        
        # Create tabs for different strategies
        tab1, tab2 = st.tabs(["Moving Average Signals", "RSI Signals"])
        
        with tab1:
            fig_ma = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.05,
                row_heights=[0.7, 0.3],
                subplot_titles=(f'{ticker} Price with MA Crossover Signals', 'Moving Averages')
            )
            
            # Price and signals
            fig_ma.add_trace(go.Scatter(
                x=ma_results.index,
                y=ma_results['Close'],
                name='Price',
                line=dict(color='lightgray', width=1)
            ), row=1, col=1)
            
            # Buy signals
            buy_signals = ma_results[ma_results['MA_Position'] == 2]
            fig_ma.add_trace(go.Scatter(
                x=buy_signals.index,
                y=buy_signals['Close'],
                mode='markers',
                name='Buy Signal',
                marker=dict(color='green', size=10, symbol='triangle-up')
            ), row=1, col=1)
            
            # Sell signals
            sell_signals = ma_results[ma_results['MA_Position'] == -2]
            fig_ma.add_trace(go.Scatter(
                x=sell_signals.index,
                y=sell_signals['Close'],
                mode='markers',
                name='Sell Signal',
                marker=dict(color='red', size=10, symbol='triangle-down')
            ), row=1, col=1)
            
            # Moving averages
            fig_ma.add_trace(go.Scatter(
                x=ma_results.index,
                y=ma_results['MA_Short'],
                name=f'MA {ma_short}',
                line=dict(color='blue', width=1.5)
            ), row=2, col=1)
            
            fig_ma.add_trace(go.Scatter(
                x=ma_results.index,
                y=ma_results['MA_Long'],
                name=f'MA {ma_long}',
                line=dict(color='orange', width=1.5)
            ), row=2, col=1)
            
            fig_ma.update_layout(height=600, hovermode='x unified')
            fig_ma.update_yaxes(title_text="Price ($)", row=1, col=1)
            fig_ma.update_yaxes(title_text="MA Value", row=2, col=1)
            
            st.plotly_chart(fig_ma, use_container_width=True)
            
            st.info(f"🔍 **Strategy Logic**: Buy when MA{ma_short} crosses above MA{ma_long} (Golden Cross), Sell when MA{ma_short} crosses below MA{ma_long} (Death Cross)")
        
        with tab2:
            fig_rsi = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.05,
                row_heights=[0.6, 0.4],
                subplot_titles=(f'{ticker} Price with RSI Signals', 'RSI Indicator')
            )
            
            # Price and signals
            fig_rsi.add_trace(go.Scatter(
                x=rsi_results.index,
                y=rsi_results['Close'],
                name='Price',
                line=dict(color='lightgray', width=1)
            ), row=1, col=1)
            
            # Buy signals (RSI < oversold)
            buy_signals_rsi = rsi_results[rsi_results['RSI_Signal'] == 1]
            fig_rsi.add_trace(go.Scatter(
                x=buy_signals_rsi.index,
                y=buy_signals_rsi['Close'],
                mode='markers',
                name='Buy Signal (Oversold)',
                marker=dict(color='green', size=10, symbol='triangle-up')
            ), row=1, col=1)
            
            # Sell signals (RSI > overbought)
            sell_signals_rsi = rsi_results[rsi_results['RSI_Signal'] == -1]
            fig_rsi.add_trace(go.Scatter(
                x=sell_signals_rsi.index,
                y=sell_signals_rsi['Close'],
                mode='markers',
                name='Sell Signal (Overbought)',
                marker=dict(color='red', size=10, symbol='triangle-down')
            ), row=1, col=1)
            
            # RSI indicator
            fig_rsi.add_trace(go.Scatter(
                x=rsi_results.index,
                y=rsi_results['RSI'],
                name='RSI',
                line=dict(color='purple', width=2)
            ), row=2, col=1)
            
            # RSI thresholds
            fig_rsi.add_hline(y=rsi_overbought, line_dash="dash", line_color="red", 
                             annotation_text="Overbought", row=2, col=1)
            fig_rsi.add_hline(y=rsi_oversold, line_dash="dash", line_color="green",
                             annotation_text="Oversold", row=2, col=1)
            fig_rsi.add_hline(y=50, line_dash="dot", line_color="gray", row=2, col=1)
            
            fig_rsi.update_layout(height=600, hovermode='x unified')
            fig_rsi.update_yaxes(title_text="Price ($)", row=1, col=1)
            fig_rsi.update_yaxes(title_text="RSI Value", range=[0, 100], row=2, col=1)
            
            st.plotly_chart(fig_rsi, use_container_width=True)
            
            st.info(f"🔍 **Strategy Logic**: Buy when RSI < {rsi_oversold} (oversold), Sell when RSI > {rsi_overbought} (overbought)")
        
        # === DRAWDOWN ANALYSIS ===
        st.header("📉 Drawdown Analysis")
        
        # Calculate drawdowns
        def calculate_drawdown_series(returns):
            cumulative = (1 + returns).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max * 100
            return drawdown
        
        ma_drawdown = calculate_drawdown_series(ma_results['Strategy_Returns'])
        rsi_drawdown = calculate_drawdown_series(rsi_results['Strategy_Returns'])
        bh_drawdown = calculate_drawdown_series(bh_data['BH_Returns'])
        
        fig_dd = go.Figure()
        
        fig_dd.add_trace(go.Scatter(
            x=ma_results.index,
            y=ma_drawdown,
            name='MA Strategy',
            fill='tozeroy',
            line=dict(color='#2E86DE', width=1)
        ))
        
        fig_dd.add_trace(go.Scatter(
            x=rsi_results.index,
            y=rsi_drawdown,
            name='RSI Strategy',
            fill='tozeroy',
            line=dict(color='#F39C12', width=1)
        ))
        
        fig_dd.add_trace(go.Scatter(
            x=bh_data.index,
            y=bh_drawdown,
            name='Buy & Hold',
            fill='tozeroy',
            line=dict(color='#27AE60', width=1)
        ))
        
        fig_dd.update_layout(
            title="Underwater Equity Curve (Drawdown from Peak)",
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            hovermode='x unified',
            height=400
        )
        
        st.plotly_chart(fig_dd, use_container_width=True)
        
        st.info("💡 **Interpretation**: Lower drawdowns indicate better capital preservation during market downturns. Time spent 'underwater' shows recovery speed.")
        
        # === MONTE CARLO SIMULATION (DAY 7) ===
        if run_monte_carlo:
            st.header("🎲 Monte Carlo Simulation - Statistical Validation")
            
            st.info("""
            **What is Monte Carlo Simulation?**
            
            Monte Carlo runs your strategy 100s of times with randomized data sequences to test robustness. 
            This separates lucky backtests from genuinely robust strategies by showing the probability distribution 
            of returns rather than a single result.
            """)
            
            # Run Monte Carlo for both strategies
            with st.spinner(f'🎲 Running {mc_simulations} Monte Carlo simulations... This may take 30-60 seconds...'):
                mc_simulator = MonteCarloSimulator(
                    ticker=ticker,
                    start_date=start_date.strftime('%Y-%m-%d'),
                    end_date=end_date.strftime('%Y-%m-%d'),
                    initial_capital=initial_capital
                )
                
                # MA Monte Carlo
                ma_mc_results = mc_simulator.run_simulation(
                    strategy_type='MA',
                    n_simulations=mc_simulations,
                    ma_short=ma_short,
                    ma_long=ma_long,
                    position_size=position_size
                )
                ma_mc_results = mc_simulator.compare_to_benchmark(ma_mc_results, bh_metrics['Total Return (%)'])
                
                # RSI Monte Carlo
                rsi_mc_results = mc_simulator.run_simulation(
                    strategy_type='RSI',
                    n_simulations=mc_simulations,
                    rsi_period=rsi_period,
                    rsi_oversold=rsi_oversold,
                    rsi_overbought=rsi_overbought,
                    position_size=position_size
                )
                rsi_mc_results = mc_simulator.compare_to_benchmark(rsi_mc_results, bh_metrics['Total Return (%)'])
            
            st.success("✅ Monte Carlo simulation complete!")
            
            # Display results in tabs
            tab1, tab2 = st.tabs(["📊 Moving Average Monte Carlo", "🎯 RSI Monte Carlo"])
            
            with tab1:
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Mean Return", f"{ma_mc_results['mean_return']:.2f}%")
                with col2:
                    st.metric("Probability Positive", f"{ma_mc_results['prob_positive']:.1f}%")
                with col3:
                    st.metric("Prob. Beat Market", f"{ma_mc_results['prob_beat_market']:.1f}%")
                with col4:
                    st.metric("Std Deviation", f"{ma_mc_results['std_return']:.2f}%")
                
                # Distribution histogram
                fig_mc = go.Figure()
                fig_mc.add_trace(go.Histogram(
                    x=ma_mc_results['total_returns'],
                    nbinsx=50,
                    name='Return Distribution',
                    marker_color='#2E86DE',
                    opacity=0.7
                ))
                
                # Add vertical lines for key percentiles
                fig_mc.add_vline(x=ma_mc_results['mean_return'], line_dash="dash", 
                                line_color="red", annotation_text="Mean")
                fig_mc.add_vline(x=bh_metrics['Total Return (%)'], line_dash="dash", 
                                line_color="green", annotation_text="Buy & Hold")
                
                fig_mc.update_layout(
                    title=f"Monte Carlo Return Distribution ({mc_simulations} simulations)",
                    xaxis_title="Total Return (%)",
                    yaxis_title="Frequency",
                    height=400
                )
                st.plotly_chart(fig_mc, use_container_width=True)
                
                # Confidence intervals
                st.subheader("📊 Confidence Intervals")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("5th Percentile (Worst Case)", f"{ma_mc_results['percentile_5']:.2f}%")
                    st.metric("25th Percentile", f"{ma_mc_results['percentile_25']:.2f}%")
                with col2:
                    st.metric("75th Percentile", f"{ma_mc_results['percentile_75']:.2f}%")
                    st.metric("95th Percentile (Best Case)", f"{ma_mc_results['percentile_95']:.2f}%")
                
                st.info(f"""
                **Interpretation:**
                - **Mean Return**: {ma_mc_results['mean_return']:.2f}% (average across all simulations)
                - **Probability of Profit**: {ma_mc_results['prob_positive']:.1f}% chance of positive return
                - **Probability of Beating Market**: {ma_mc_results['prob_beat_market']:.1f}% chance of outperforming buy-and-hold
                - **90% Confidence Interval**: Returns likely between {ma_mc_results['percentile_5']:.1f}% and {ma_mc_results['percentile_95']:.1f}%
                """)
            
            with tab2:
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Mean Return", f"{rsi_mc_results['mean_return']:.2f}%")
                with col2:
                    st.metric("Probability Positive", f"{rsi_mc_results['prob_positive']:.1f}%")
                with col3:
                    st.metric("Prob. Beat Market", f"{rsi_mc_results['prob_beat_market']:.1f}%")
                with col4:
                    st.metric("Std Deviation", f"{rsi_mc_results['std_return']:.2f}%")
                
                # Distribution histogram
                fig_mc = go.Figure()
                fig_mc.add_trace(go.Histogram(
                    x=rsi_mc_results['total_returns'],
                    nbinsx=50,
                    name='Return Distribution',
                    marker_color='#F39C12',
                    opacity=0.7
                ))
                
                # Add vertical lines for key percentiles
                fig_mc.add_vline(x=rsi_mc_results['mean_return'], line_dash="dash", 
                                line_color="red", annotation_text="Mean")
                fig_mc.add_vline(x=bh_metrics['Total Return (%)'], line_dash="dash", 
                                line_color="green", annotation_text="Buy & Hold")
                
                fig_mc.update_layout(
                    title=f"Monte Carlo Return Distribution ({mc_simulations} simulations)",
                    xaxis_title="Total Return (%)",
                    yaxis_title="Frequency",
                    height=400
                )
                st.plotly_chart(fig_mc, use_container_width=True)
                
                # Confidence intervals
                st.subheader("📊 Confidence Intervals")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("5th Percentile (Worst Case)", f"{rsi_mc_results['percentile_5']:.2f}%")
                    st.metric("25th Percentile", f"{rsi_mc_results['percentile_25']:.2f}%")
                with col2:
                    st.metric("75th Percentile", f"{rsi_mc_results['percentile_75']:.2f}%")
                    st.metric("95th Percentile (Best Case)", f"{rsi_mc_results['percentile_95']:.2f}%")
                
                st.info(f"""
                **Interpretation:**
                - **Mean Return**: {rsi_mc_results['mean_return']:.2f}% (average across all simulations)
                - **Probability of Profit**: {rsi_mc_results['prob_positive']:.1f}% chance of positive return
                - **Probability of Beating Market**: {rsi_mc_results['prob_beat_market']:.1f}% chance of outperforming buy-and-hold
                - **90% Confidence Interval**: Returns likely between {rsi_mc_results['percentile_5']:.1f}% and {rsi_mc_results['percentile_95']:.1f}%
                """)
            
            # Strategy comparison
            st.subheader("🏆 Monte Carlo Strategy Comparison")
            comparison_df = pd.DataFrame({
                'Metric': [
                    'Mean Return (%)',
                    'Probability Positive (%)',
                    'Prob. Beat Market (%)',
                    'Std Deviation (%)',
                    '5th Percentile (%)',
                    '95th Percentile (%)'
                ],
                'Moving Average': [
                    f"{ma_mc_results['mean_return']:.2f}",
                    f"{ma_mc_results['prob_positive']:.1f}",
                    f"{ma_mc_results['prob_beat_market']:.1f}",
                    f"{ma_mc_results['std_return']:.2f}",
                    f"{ma_mc_results['percentile_5']:.2f}",
                    f"{ma_mc_results['percentile_95']:.2f}"
                ],
                'RSI': [
                    f"{rsi_mc_results['mean_return']:.2f}",
                    f"{rsi_mc_results['prob_positive']:.1f}",
                    f"{rsi_mc_results['prob_beat_market']:.1f}",
                    f"{rsi_mc_results['std_return']:.2f}",
                    f"{rsi_mc_results['percentile_5']:.2f}",
                    f"{rsi_mc_results['percentile_95']:.2f}"
                ],
                'Buy & Hold Benchmark': [
                    f"{bh_metrics['Total Return (%)']}",
                    'N/A',
                    '100.0',
                    f"{bh_metrics['Volatility (%)']}",
                    'N/A',
                    'N/A'
                ]
            })
            st.dataframe(comparison_df, use_container_width=True)
            
            st.success("""
            ✅ **Monte Carlo validates strategy robustness!** 
            
            If probability of positive return > 50% and probability of beating market > 50%, 
            the strategy has statistical merit beyond a single lucky backtest.
            """)
        
        # === INSIGHTS ===
        st.header("💡 Key Insights & Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🏆 Best Strategy (Risk-Adjusted)")
            best_strategy = max(
                [('Moving Average', ma_metrics['Sharpe Ratio']),
                 ('RSI', rsi_metrics['Sharpe Ratio']),
                 ('Buy & Hold', bh_metrics['Sharpe Ratio'])],
                key=lambda x: x[1]
            )
            st.success(f"**{best_strategy[0]}** has the highest Sharpe Ratio ({best_strategy[1]})")
            
            st.subheader("🛡️ Most Stable Strategy")
            least_dd = min(
                [('Moving Average', ma_metrics['Max Drawdown (%)']),
                 ('RSI', rsi_metrics['Max Drawdown (%)']),
                 ('Buy & Hold', bh_metrics['Max Drawdown (%)'])],
                key=lambda x: abs(x[1])
            )
            st.success(f"**{least_dd[0]}** has the lowest drawdown ({least_dd[1]}%)")
            
            st.subheader("🎯 Best Downside Protection")
            best_sortino = max(
                [('Moving Average', ma_advanced['Sortino Ratio']),
                 ('RSI', rsi_advanced['Sortino Ratio']),
                 ('Buy & Hold', bh_sortino)],
                key=lambda x: x[1] if x[1] != 'inf' and x[1] != np.inf else 0
            )
            st.success(f"**{best_sortino[0]}** has the best Sortino Ratio ({best_sortino[1]})")
        
        with col2:
            st.subheader("📊 Market Regime Analysis")
            if bh_metrics['Total Return (%)'] > ma_metrics['Total Return (%)'] * 1.5:
                st.warning("⚠️ **Strong Uptrend Detected** - Buy & Hold significantly outperformed. Active strategies entered late after moves already happened (lagging indicators).")
            elif ma_metrics['Sharpe Ratio'] > bh_metrics['Sharpe Ratio']:
                st.info("📊 **Volatile/Choppy Market** - Active strategies provided better risk-adjusted returns")
            else:
                st.info("📊 **Mixed Market Conditions** - Performance varies by strategy")
            
            st.subheader("💰 Transaction Cost Impact")
            if ma_advanced['Number of Trades'] > 0:
                cost_impact = position_size * initial_capital * 0.001 * ma_advanced['Number of Trades']
                st.info(f"💡 MA Strategy: ~${cost_impact:,.0f} lost to transaction costs ({ma_advanced['Number of Trades']} trades)")
            if rsi_advanced['Number of Trades'] > 0:
                cost_impact = position_size * initial_capital * 0.001 * rsi_advanced['Number of Trades']
                st.info(f"💡 RSI Strategy: ~${cost_impact:,.0f} lost to transaction costs ({rsi_advanced['Number of Trades']} trades)")
            
            st.subheader("⚠️ Strategy Limitations")
            st.warning("""
**Why strategies might lose money:**
- **MA Strategy**: Lagging indicator—enters late after trends start, exits late after reversals
- **RSI Strategy**: Fails in strong trending markets (keeps buying dips in downtrends)
- **Best Practice**: Use regime detection to switch strategies based on market conditions
            """)
        
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        st.info("💡 Try a different ticker or date range")

else:
    # Initial state - show instructions
    st.info("👈 **Configure parameters in the sidebar and click 'Run Backtest' to begin**")
    
    st.markdown("""
    ### 🎯 How to Use This Backtester
    
    1. **Select a Stock**: Enter any valid ticker (AAPL, MSFT, GOOGL, etc.)
    2. **Choose Time Period**: Select how many years of historical data to analyze
    3. **Adjust Strategy Parameters**: 
        - Moving Average: Short/Long periods
        - RSI: Period and overbought/oversold thresholds
    4. **Set Position Size**: Control risk by adjusting capital allocation
    5. **Run Backtest**: Click the button to execute all strategies """)