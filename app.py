import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from backtester_core import TradingBacktester
from advanced_metrics import AdvancedMetrics
from monte_carlo_module import MonteCarloSimulator

st.set_page_config(page_title="Trading Strategy Backtester", page_icon="📈", layout="wide")

st.title("📈 Smart Trading Strategy Backtester")
st.markdown("**Compare MA vs RSI vs Buy & Hold with risk-adjusted metrics + Monte Carlo validation**")

# Sidebar
st.sidebar.header("⚙️ Configuration")

ticker = st.sidebar.text_input("Stock Ticker", value="AAPL").upper()
years_back = st.sidebar.selectbox("Years of Data", [1, 2, 3, 5], index=2)

end_date = datetime.now()
start_date = end_date - timedelta(days=365 * years_back)

initial_capital = st.sidebar.number_input("Initial Capital ($)", min_value=1000, value=100000, step=10000)

st.sidebar.subheader("Moving Average")
ma_short = st.sidebar.slider("Short MA", 10, 100, 50, 5)
ma_long = st.sidebar.slider("Long MA", 100, 300, 200, 10)

st.sidebar.subheader("RSI")
rsi_period = st.sidebar.slider("RSI Period", 7, 21, 14, 1)
rsi_oversold = st.sidebar.slider("Oversold", 20, 40, 30, 5)
rsi_overbought = st.sidebar.slider("Overbought", 60, 80, 70, 5)

st.sidebar.subheader("Risk / Costs")
position_size = st.sidebar.slider("Position Size (%)", 50, 100, 95, 5) / 100
tcost = st.sidebar.slider("Transaction Cost", 0.0, 0.01, 0.001, 0.0005)
slip = st.sidebar.slider("Slippage", 0.0, 0.01, 0.0005, 0.0005)

st.sidebar.subheader("🎲 Monte Carlo")
run_monte_carlo = st.sidebar.checkbox("Enable Monte Carlo", value=False)
mc_sims = st.sidebar.slider("Simulations", 100, 2000, 500, 100) if run_monte_carlo else 0

run_button = st.sidebar.button("🚀 Run Backtest", type="primary", use_container_width=True)

if not run_button:
    st.info("👈 Configure parameters in the sidebar and click **Run Backtest**")
    st.stop()

try:
    with st.spinner(f"Fetching data for {ticker}..."):
        bt = TradingBacktester(
            ticker=ticker,
            start_date=start_date.strftime("%Y-%m-%d"),
            end_date=end_date.strftime("%Y-%m-%d"),
            initial_capital=initial_capital,
            transaction_cost=tcost,
            slippage=slip
        )
    st.success(f"✅ Loaded {len(bt.data)} trading days")

    with st.spinner("Running strategies..."):
        # MA
        ma_sig = bt.calculate_moving_average_signals(ma_short, ma_long)
        ma_sig["Position"] = (ma_sig["Position"] * position_size)  # scale exposure
        ma_res = bt.backtest_strategy(ma_sig, position_col="Position")
        ma_metrics = bt.calculate_metrics(ma_res["Portfolio_Value"], ma_res["Strategy_Returns"])

        # RSI
        rsi_sig = bt.calculate_rsi_signals(rsi_period, rsi_oversold, rsi_overbought)
        rsi_sig["Position"] = (rsi_sig["Position"] * position_size)
        rsi_res = bt.backtest_strategy(rsi_sig, position_col="Position")
        rsi_metrics = bt.calculate_metrics(rsi_res["Portfolio_Value"], rsi_res["Strategy_Returns"])

        # Buy & Hold
        bh = bt.calculate_buy_and_hold()
        bh_metrics = bt.calculate_metrics(bh["BH_Portfolio_Value"], bh["BH_Returns"])

        # Advanced metrics + trades
        adv = AdvancedMetrics(initial_capital=initial_capital)

        ma_adv, ma_trades = adv.calculate_all_metrics(
            ma_res["Portfolio_Value"], ma_res["Strategy_Returns"], ma_sig, position_col="Position"
        )
        rsi_adv, rsi_trades = adv.calculate_all_metrics(
            rsi_res["Portfolio_Value"], rsi_res["Strategy_Returns"], rsi_sig, position_col="Position"
        )
        bh_sortino = adv.calculate_sortino_ratio(bh["BH_Returns"])
        bh_calmar = adv.calculate_calmar_ratio(bh["BH_Returns"], bh["BH_Portfolio_Value"])

    # Comparison table
    st.header("📊 Strategy Performance Comparison")
    metrics_df = pd.DataFrame({
        "Moving Average": [
            f"{ma_metrics['Total Return (%)']}%",
            f"{ma_metrics['CAGR (%)']}%",
            f"{ma_metrics['Volatility (%)']}%",
            ma_metrics["Sharpe Ratio"],
            ma_adv["Sortino Ratio"],
            ma_adv["Calmar Ratio"],
            f"{ma_metrics['Max Drawdown (%)']}%",
            f"{ma_adv['Win Rate (%)']}%",
            ma_adv["Profit Factor"],
            ma_adv["Number of Trades"],
            f"${ma_metrics['Final Value ($)']:,.2f}"
        ],
        "RSI Mean Reversion": [
            f"{rsi_metrics['Total Return (%)']}%",
            f"{rsi_metrics['CAGR (%)']}%",
            f"{rsi_metrics['Volatility (%)']}%",
            rsi_metrics["Sharpe Ratio"],
            rsi_adv["Sortino Ratio"],
            rsi_adv["Calmar Ratio"],
            f"{rsi_metrics['Max Drawdown (%)']}%",
            f"{rsi_adv['Win Rate (%)']}%",
            rsi_adv["Profit Factor"],
            rsi_adv["Number of Trades"],
            f"${rsi_metrics['Final Value ($)']:,.2f}"
        ],
        "Buy & Hold": [
            f"{bh_metrics['Total Return (%)']}%",
            f"{bh_metrics['CAGR (%)']}%",
            f"{bh_metrics['Volatility (%)']}%",
            bh_metrics["Sharpe Ratio"],
            bh_sortino,
            bh_calmar,
            f"{bh_metrics['Max Drawdown (%)']}%",
            "N/A",
            "N/A",
            "1",
            f"${bh_metrics['Final Value ($)']:,.2f}"
        ]
    }, index=[
        "📈 Total Return",
        "📊 CAGR",
        "📉 Volatility",
        "⚡ Sharpe Ratio",
        "🎯 Sortino Ratio",
        "🏆 Calmar Ratio",
        "📉 Max Drawdown",
        "✅ Win Rate",
        "💰 Profit Factor",
        "🔄 # of Trades",
        "💵 Final Value"
    ])
    st.dataframe(metrics_df, use_container_width=True)

    # Equity chart
    st.header("📈 Portfolio Value Over Time")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ma_res.index, y=ma_res["Portfolio_Value"], name=f"MA ({ma_short}/{ma_long})"))
    fig.add_trace(go.Scatter(x=rsi_res.index, y=rsi_res["Portfolio_Value"], name=f"RSI ({rsi_period})"))
    fig.add_trace(go.Scatter(x=bh.index, y=bh["BH_Portfolio_Value"], name="Buy & Hold", line=dict(dash="dash")))
    fig.add_hline(y=initial_capital, line_dash="dot", annotation_text="Initial Capital")
    fig.update_layout(height=450, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    # Trades tabs
    st.header("📋 Trade Analysis")
    t1, t2 = st.tabs(["📊 MA Trades", "🎯 RSI Trades"])

    def show_trades(trades_df, adv_stats):
        if trades_df is None or trades_df.empty:
            st.warning("No trades in this period.")
            return
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Win Rate", f"{adv_stats['Win Rate (%)']}%")
        c2.metric("Profit Factor", f"{adv_stats['Profit Factor']}")
        c3.metric("Best Trade", f"{adv_stats['Best Trade (%)']}%")
        c4.metric("Worst Trade", f"{adv_stats['Worst Trade (%)']}%")

        display_df = trades_df.copy()
        display_df["Entry Price"] = display_df["Entry Price"].map(lambda x: f"${x:.2f}")
        display_df["Exit Price"] = display_df["Exit Price"].map(lambda x: f"${x:.2f}")
        display_df["Return (%)"] = display_df["Return (%)"].map(lambda x: f"{x:.2f}%")
        st.dataframe(display_df, use_container_width=True, height=280)

    with t1:
        show_trades(ma_trades, ma_adv)
    with t2:
        show_trades(rsi_trades, rsi_adv)

    # Drawdown chart
    st.header("📉 Drawdown Analysis")

    def drawdown_series(daily_returns: pd.Series):
        cum = (1 + daily_returns.fillna(0)).cumprod()
        peak = cum.cummax()
        return (cum / peak - 1) * 100

    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=ma_res.index, y=drawdown_series(ma_res["Strategy_Returns"]), name="MA", fill="tozeroy"))
    fig_dd.add_trace(go.Scatter(x=rsi_res.index, y=drawdown_series(rsi_res["Strategy_Returns"]), name="RSI", fill="tozeroy"))
    fig_dd.add_trace(go.Scatter(x=bh.index, y=drawdown_series(bh["BH_Returns"]), name="Buy&Hold", fill="tozeroy"))
    fig_dd.update_layout(height=380, hovermode="x unified")
    st.plotly_chart(fig_dd, use_container_width=True)

    # Monte Carlo
    if run_monte_carlo:
        st.header("🎲 Monte Carlo Validation (Bootstrap Returns)")
        mc = MonteCarloSimulator(initial_capital=initial_capital)

        bh_total_ret = bh_metrics["Total Return (%)"]

        ma_mc = mc.run_simulation(ma_res["Strategy_Returns"], n_simulations=mc_sims)
        ma_mc = mc.compare_to_benchmark(ma_mc, bh_total_ret)

        rsi_mc = mc.run_simulation(rsi_res["Strategy_Returns"], n_simulations=mc_sims)
        rsi_mc = mc.compare_to_benchmark(rsi_mc, bh_total_ret)

        tab1, tab2 = st.tabs(["MA Monte Carlo", "RSI Monte Carlo"])

        def show_mc(res, color_name="blue"):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mean Return", f"{res['mean_return']:.2f}%")
            c2.metric("Prob Positive", f"{res['prob_positive']:.1f}%")
            c3.metric("Prob Beat B&H", f"{res['prob_beat_market']:.1f}%")
            c4.metric("Std Dev", f"{res['std_return']:.2f}%")

            fig = go.Figure()
            fig.add_trace(go.Histogram(x=res["total_returns"], nbinsx=50))
            fig.add_vline(x=res["mean_return"], line_dash="dash", annotation_text="Mean")
            fig.add_vline(x=bh_total_ret, line_dash="dash", annotation_text="Buy&Hold")
            fig.update_layout(height=380, xaxis_title="Total Return (%)", yaxis_title="Frequency")
            st.plotly_chart(fig, use_container_width=True)

        with tab1:
            show_mc(ma_mc)
        with tab2:
            show_mc(rsi_mc)

except Exception as e:
    st.error(f"❌ Error: {e}")
    st.info("Try a different ticker or a longer date range.")
