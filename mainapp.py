import streamlit as st
import vectorbt as vbt
import pandas as pd
import numpy as np
import plotly.graph_objs as go
from datetime import datetime
import pytz
from keras.models import Sequential
from keras.layers import LSTM, GRU, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
from scipy.optimize import minimize

# Convert date to datetime with timezone
def convert_to_timezone_aware(date_obj):
    return datetime.combine(date_obj, datetime.min.time()).replace(tzinfo=pytz.UTC)

def calculate_portfolio_performance(weights, mean_returns, cov_matrix):
    portfolio_return = np.sum(mean_returns * weights) * 252  # Annualize
    portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)  # Annualize
    return portfolio_return, portfolio_volatility

def neg_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate=0.01):
    p_return, p_volatility = calculate_portfolio_performance(weights, mean_returns, cov_matrix)
    if p_volatility == 0:
        return 1e10  # Penalize zero volatility portfolios
    return -(p_return - risk_free_rate) / p_volatility

# Streamlit interface
st.set_page_config(page_title='Algorithmic Trading', layout='wide')
st.title("Algorithmic Trading & Portfolio Optimization")

# Hide the Deploy button, menu, and footer
st.markdown("""
    <style>
        #MainMenu {visibility: hidden;}
        header {visibility: hidden;}
        footer {visibility: hidden;}
        button[kind="icon"] {display: none !important;}
    </style>
    """, unsafe_allow_html=True)

# Sidebar for inputs
with st.sidebar:
    st.header("Strategy Controls")

    symbol = st.text_input("Enter the symbol (e.g., 'AAPL')", value="HDFCBANK.NS")
    start_date = st.date_input("Start Date", value=pd.to_datetime("2010-01-01"))
    end_date = st.date_input("End Date", value=pd.to_datetime("2023-01-01"))

    short_ema_period = st.number_input("Short EMA Period", value=10, min_value=1)
    long_ema_period = st.number_input("Long EMA Period", value=20, min_value=1)

    bollinger_window = st.number_input("Bollinger Bands Window", value=20, min_value=1)
    rsi_period = st.number_input("RSI Period", value=14, min_value=1)
    macd_fast = st.number_input("MACD Fast Period", value=12, min_value=1)
    macd_slow = st.number_input("MACD Slow Period", value=26, min_value=1)
    atr_period = st.number_input("ATR Period", value=14, min_value=1)
    atr_multiplier = st.number_input("ATR Multiplier", value=2.0, min_value=0.1, step=0.1)
    stop_loss = st.number_input("Stop Loss (%)", value=1.5, min_value=0.1, step=0.1)

    st.header("Backtesting Controls")
    initial_equity = st.number_input("Initial Equity", value=200000)
    size = '75'  # Hidden input value
    size_type = 'percent'  # Default hidden value
    fees = st.number_input("Fees (as %)", value=0.05, format="%.4f")
    direction = 'longonly'
    backtest_clicked = st.button("Backtest")

    st.header("Portfolio Optimization")
    symbols_input = st.text_area("Enter stock symbols (comma-separated)", value="AAPL, MSFT, GOOGL")
    weights_input = st.text_area("Enter weights for each stock (comma-separated, optional)", value="")
    optimize_clicked = st.button("Optimize Portfolio")

# Initialize timezone-aware dates with None
start_date_tz = convert_to_timezone_aware(start_date)
end_date_tz = convert_to_timezone_aware(end_date)
today_date_tz = convert_to_timezone_aware(datetime.now())

if backtest_clicked:
    start_date_tz = convert_to_timezone_aware(start_date)
    end_date_tz = convert_to_timezone_aware(end_date)

    # Fetch live data till today
    # today_date_tz already set above

    # Fetch data
    data = vbt.YFData.download(symbol, start=start_date_tz, end=today_date_tz).get('Close')
    high = vbt.YFData.download(symbol, start=start_date_tz, end=today_date_tz).get('High')
    low = vbt.YFData.download(symbol, start=start_date_tz, end=today_date_tz).get('Low')
    volume = vbt.YFData.download(symbol, start=start_date_tz, end=today_date_tz).get('Volume')

    # Convert data to numeric, handling errors
    data = pd.to_numeric(data, errors='coerce').fillna(0)
    high = pd.to_numeric(high, errors='coerce').fillna(0)
    low = pd.to_numeric(low, errors='coerce').fillna(0)
    volume = pd.to_numeric(volume, errors='coerce').fillna(0)

    # Define strategies
    short_ema = vbt.MA.run(data, short_ema_period, short_name='fast', ewm=True)
    long_ema = vbt.MA.run(data, long_ema_period, short_name='slow', ewm=True)
    bollinger = vbt.BBANDS.run(data, bollinger_window)
    rsi = vbt.RSI.run(data, rsi_period)
    macd = vbt.MACD.run(data, macd_fast, macd_slow)
    atr = vbt.ATR.run(high, low, data, atr_period).atr

    volume_threshold = volume.rolling(5).mean()
    volatility = atr.rolling(10).mean()

    entries = ((short_ema.ma_crossed_above(long_ema)) | (data > bollinger.upper) | (rsi.rsi < 30) | (macd.macd > macd.signal)) & (volume > volume_threshold) & (volatility > atr_multiplier)
    exits = ((short_ema.ma_crossed_below(long_ema)) | (data < bollinger.lower) | (rsi.rsi > 70) | (macd.macd < macd.signal) | (data < (data - atr * atr_multiplier)))

    size_value = float(size) / 100.0 if size_type == 'percent' else float(size)

    portfolio = vbt.Portfolio.from_signals(
        data, entries, exits,
        direction=direction,
        size=size_value,
        size_type=size_type,
        fees=fees/100,
        init_cash=initial_equity,
        freq='1D',
        min_size=1,
        size_granularity=1
    )

    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(["Backtesting Stats", "List of Trades",
                                                  "Equity Curve", "Drawdown", "Portfolio Plot", "Suggested Stocks" ,"Stock Prediction"])

    with tab1:
        st.markdown("Backtesting Stats:")
        stats = portfolio.stats()
        stats = {k: str(v) if isinstance(v, pd.Timedelta) else v for k, v in stats.items()}
        stats_df = pd.DataFrame(stats.items(), columns=["Metric", "Value"])
        
        # Convert all columns to strings to avoid ArrowTypeError
        stats_df = stats_df.astype(str)
        
        st.dataframe(stats_df, height=800)

    with tab2:
        st.markdown("List of Trades:")
        trades_df = portfolio.trades.records_readable
        trades_df = trades_df.round(2)
        trades_df.index.name = 'Trade No'
        trades_df.drop(trades_df.columns[[0, 1]], axis=1, inplace=True)
        
        # Convert all columns to strings to avoid ArrowTypeError
        trades_df = trades_df.astype(str)
        
        st.dataframe(trades_df, width=800, height=600)

    with tab3:
        equity_trace = go.Scatter(x=portfolio.value().index, y=portfolio.value(), mode='lines', name='Equity', line=dict(color='green'))
        equity_fig = go.Figure(data=[equity_trace])
        equity_fig.update_layout(title='Equity Curve', xaxis_title='Date', yaxis_title='Equity')
        st.plotly_chart(equity_fig)

    with tab4:
        drawdown_trace = go.Scatter(x=portfolio.drawdown().index, y=portfolio.drawdown() * 100, mode='lines', fill='tozeroy', line=dict(color='red'))
        drawdown_fig = go.Figure(data=[drawdown_trace])
        drawdown_fig.update_layout(title='Drawdown Curve', xaxis_title='Date', yaxis_title='% Drawdown')
        st.plotly_chart(drawdown_fig)

    with tab5:
        st.markdown("Portfolio Plot:")
        st.plotly_chart(portfolio.plot())

    with tab6:
        st.markdown("### Suggested Symbols for Investment")

        st.info("Running backtests on selected symbols using your strategy...")

        top_symbols = ['TCS.NS', 'INFY.NS', 'RELIANCE.NS', 'HDFCBANK.NS', 'ICICIBANK.NS', 'KOTAKBANK.NS', 
                       'LT.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'WIPRO.NS']

        suggestion_results = []

        for sym in top_symbols:
            try:
                data_s = vbt.YFData.download(sym, start=start_date_tz, end=today_date_tz).get('Close')
                high_s = vbt.YFData.download(sym, start=start_date_tz, end=today_date_tz).get('High')
                low_s = vbt.YFData.download(sym, start=start_date_tz, end=today_date_tz).get('Low')
                volume_s = vbt.YFData.download(sym, start=start_date_tz, end=today_date_tz).get('Volume')

                data_s = pd.to_numeric(data_s, errors='coerce').fillna(0)
                high_s = pd.to_numeric(high_s, errors='coerce').fillna(0)
                low_s = pd.to_numeric(low_s, errors='coerce').fillna(0)
                volume_s = pd.to_numeric(volume_s, errors='coerce').fillna(0)

                # Indicators
                short_ema_s = vbt.MA.run(data_s, short_ema_period, short_name='fast', ewm=True)
                long_ema_s = vbt.MA.run(data_s, long_ema_period, short_name='slow', ewm=True)
                bollinger_s = vbt.BBANDS.run(data_s, bollinger_window)
                rsi_s = vbt.RSI.run(data_s, rsi_period)
                macd_s = vbt.MACD.run(data_s, macd_fast, macd_slow)
                atr_s = vbt.ATR.run(high_s, low_s, data_s, atr_period).atr

                volume_threshold_s = volume_s.rolling(5).mean()
                volatility_s = atr_s.rolling(10).mean()

                entries_s = ((short_ema_s.ma_crossed_above(long_ema_s)) | (data_s > bollinger_s.upper) | 
                             (rsi_s.rsi < 30) | (macd_s.macd > macd_s.signal)) & (volume_s > volume_threshold_s) & (volatility_s > atr_multiplier)
                exits_s = ((short_ema_s.ma_crossed_below(long_ema_s)) | (data_s < bollinger_s.lower) | 
                           (rsi_s.rsi > 70) | (macd_s.macd < macd_s.signal) | (data_s < (data_s - atr_s * atr_multiplier)))

                pf_s = vbt.Portfolio.from_signals(
                    data_s, entries_s, exits_s,
                    direction=direction,
                    size=size_value,
                    size_type=size_type,
                    fees=fees/100,
                    init_cash=initial_equity,
                    freq='1D',
                    min_size=1,
                    size_granularity=1
                )

                capital_return = pf_s.final_value() - pf_s.init_cash
                sharpe = pf_s.sharpe_ratio()
                suggestion_results.append((sym, capital_return, sharpe))

            except Exception as e:
                st.warning(f"Failed for {sym}: {e}")
                continue

        result_df = pd.DataFrame(suggestion_results, columns=["Symbol", "Capital Return (₹)", "Sharpe Ratio"])
        result_df = result_df.sort_values(by="Capital Return (₹)", ascending=False).reset_index(drop=True)

        st.success("Top 3 Suggested Symbols:")
        st.dataframe(result_df.head(3))

        st.markdown("📈 Full Backtest Results for All Symbols:")
        st.dataframe(result_df)        

    with tab7:
        st.markdown("Stock Price Prediction ")

        # Normalize data
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(data.values.reshape(-1, 1))

        # Function to create sequences
        def create_sequences(data, seq_length=15):
            sequences, labels = [], []
            for i in range(len(data) - seq_length):
                sequences.append(data[i:i+seq_length])
                labels.append(data[i+seq_length])
            return np.array(sequences), np.array(labels)

        X_train, y_train = create_sequences(scaled_data)

        # Define and train model
        model = Sequential([
            LSTM(60, return_sequences=True, input_shape=(15, 1)),
            Dropout(0.3),
            GRU(60),
            Dropout(0.3),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(X_train, y_train, epochs=30, batch_size=16, verbose=0)

        # Predict Next 10 Days
        future_predictions = []
        last_sequence = scaled_data[-15:]  # Take last 15 days as input

        for _ in range(10):  
            next_day_pred = model.predict(last_sequence.reshape(1, 15, 1), verbose=0)
            future_predictions.append(next_day_pred[0, 0])
            last_sequence = np.append(last_sequence[1:], next_day_pred, axis=0)

        future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1)).flatten()

        # Create future dates
        future_dates = pd.date_range(data.index[-1] + pd.Timedelta(days=1), periods=10)

        # Plot Actual and Predicted Prices
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=data.index, open=data, high=high, low=low, close=data, name='Candlestick'))
        fig.add_trace(go.Scatter(x=future_dates, y=future_predictions, mode='lines', name='Predicted Price', line=dict(color='blue')))

        st.plotly_chart(fig)

# --- Portfolio Optimization Logic ---
if optimize_clicked:
    if start_date_tz is None or end_date_tz is None:
        st.error("Please run the backtest first to define the date range.")
    else:
        if not symbols_input.strip():
            st.error("Please enter at least one stock symbol for optimization.")
        else:
            symbols = [s.strip() for s in symbols_input.split(',')]
            
            # Parse weights if provided, else equal weights
            weights = None
            if weights_input.strip():
                try:
                    weights = [float(w.strip()) for w in weights_input.split(',')]
                except Exception:
                    st.error("Weights must be numeric values separated by commas.")
                    st.stop()
                if len(weights) != len(symbols):
                    st.error("Number of weights must match number of symbols.")
                    st.stop()
                # Normalize weights to sum to 1
                weights = np.array(weights)
                if np.sum(weights) == 0:
                    st.error("Sum of weights cannot be zero.")
                    st.stop()
                weights = weights / np.sum(weights)
            else:
                weights = np.array([1.0 / len(symbols)] * len(symbols))

            # Fetch adjusted close price data for all symbols
            price_data = pd.DataFrame()
            for sym in symbols:
                df = vbt.YFData.download(sym, start=start_date_tz, end=today_date_tz).get('Close')
                if df is not None and not df.empty:
                    price_data[sym] = pd.to_numeric(df, errors='coerce').fillna(0)
                else:
                    st.warning(f"No data found for symbol: {sym}")

            if price_data.empty:
                st.error("No valid price data fetched for the symbols.")
            else:
                # Calculate daily returns
                returns = price_data.pct_change().dropna()

                mean_returns = returns.mean()
                cov_matrix = returns.cov()

                # Optimization bounds and constraints
                bounds = tuple((0, 1) for _ in range(len(mean_returns)))
                constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}

                # Initial guess
                initial_guess = weights

                result = minimize(
                    neg_sharpe_ratio,
                    initial_guess,
                    args=(mean_returns.values, cov_matrix.values),
                    method='SLSQP',
                    bounds=bounds,
                    constraints=constraints
                )

                if result.success:
                    optimized_weights = result.x
                    st.success("Portfolio optimization successful!")
                    final_returns, final_volatility = calculate_portfolio_performance(optimized_weights, mean_returns.values, cov_matrix.values)
                    st.write("### Optimized Portfolio Weights:")
                    weights_df = pd.DataFrame({
                        "Symbol": mean_returns.index,
                        "Weight": optimized_weights
                    })
                    weights_df["Weight"] = weights_df["Weight"].apply(lambda x: f"{x:.4f}")
                    st.dataframe(weights_df)

                    st.write(f"*Expected Annual Return:* {final_returns:.2%}")
                    st.write(f"*Expected Annual Volatility:* {final_volatility:.2%}")

                    # Plot pie chart for optimized weights
                    pie_fig = go.Figure(data=[go.Pie(labels=mean_returns.index, values=optimized_weights, hole=0.4)])
                    pie_fig.update_layout(title="Optimized Portfolio Allocation")
                    st.plotly_chart(pie_fig)
                else:
                    st.error("Portfolio optimization failed.")

