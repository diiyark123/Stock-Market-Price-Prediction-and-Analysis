import math
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
import yfinance as yf
from typing import List, Dict, Any

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

def fetch_history(symbol: str, years: int = 4) -> pd.DataFrame:
    end = datetime.now()
    start = datetime(end.year - years, end.month, end.day)
    data = yf.download(symbol, start=start, end=end, progress=False)
    
    # Handle MultiIndex columns from yfinance
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    
    df = pd.DataFrame(data=data)
    if df.empty:
        raise ValueError("No data returned for the given symbol.")
    
    # Reset index to get Date as a column if it's in the index
    if df.index.name == 'Date' or isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
        if 'Date' not in df.columns and 'index' in df.columns:
            df = df.rename(columns={'index': 'Date'})
    
    df = df.dropna().reset_index(drop=True)
    return df


def compute_sentiment_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Add sentiment features to dataframe using rolling windows for efficiency."""
    try:
        from textblob import TextBlob
        import feedparser
        import re
        
        df = df.copy()
        df["sentiment_polarity"] = 0.0
        df["sentiment_pos_count"] = 0.0
        df["sentiment_neg_count"] = 0.0
        
        # For efficiency: compute sentiment for recent days, use rolling average for older data
        # Get current sentiment as proxy for recent sentiment
        def get_current_sentiment(sym: str) -> float:
            try:
                base = re.split(r"[\\.-]", sym)[0] if sym else sym
                rss_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={base}&lang=en-US&region=US"
                feed = feedparser.parse(rss_url)
                total_pol = 0.0
                count = 0
                for entry in feed.entries[:10]:
                    text = entry.get("title", "") + " " + entry.get("summary", "")
                    blob = TextBlob(text)
                    total_pol += blob.sentiment.polarity
                    count += 1
                return total_pol / max(count, 1)
            except:
                return 0.0
        
        current_sent = get_current_sentiment(symbol)
        
        # Use rolling window: recent 30 days get current sentiment, older days use rolling average
        # For simplicity, use a rolling average of sentiment with decay
        window = min(30, len(df))
        df.loc[df.index[-window:], "sentiment_polarity"] = current_sent
        
        # Fill older dates with rolling average (decay towards neutral)
        for i in range(len(df) - window - 1, -1, -1):
            # Decay: older sentiment gradually moves towards neutral
            decay_factor = 0.95
            df.loc[df.index[i], "sentiment_polarity"] = df.loc[df.index[i+1], "sentiment_polarity"] * decay_factor
        
        # Compute pos/neg counts from polarity
        df["sentiment_pos_count"] = (df["sentiment_polarity"] > 0.1).astype(float)
        df["sentiment_neg_count"] = (df["sentiment_polarity"] < -0.1).astype(float)
        
        # Add rolling averages for better features
        df["sentiment_ma_7"] = df["sentiment_polarity"].rolling(window=7, min_periods=1).mean()
        df["sentiment_ma_30"] = df["sentiment_polarity"].rolling(window=30, min_periods=1).mean()
        
        return df.fillna(0.0)
    except Exception as e:
        # If sentiment fails, return zeros
        df = df.copy()
        df["sentiment_polarity"] = 0.0
        df["sentiment_pos_count"] = 0.0
        df["sentiment_neg_count"] = 0.0
        df["sentiment_ma_7"] = 0.0
        df["sentiment_ma_30"] = 0.0
        return df


def compute_technical_features(df: pd.DataFrame, symbol: str = "") -> pd.DataFrame:
    """
    Compute technical indicators from yfinance data.
    Adds: RSI (14), MACD (12,26,9), EMA (20, 50), Bollinger Bands (20), Volume SMA, Volatility
    """
    df = df.copy()
    
    # Handle MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    # Ensure required columns exist
    required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        return df  # Can't proceed without required columns
    
    # Convert to numeric
    for col in required_cols:
        if col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            except:
                df[col] = df[col].astype(float, errors='ignore')
    
    # 1. RSI (14)
    def calculate_rsi(series, period=14):
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    df['RSI_14'] = calculate_rsi(df['Close'], 14)
    
    # 2. MACD (12, 26, 9)
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_histogram'] = df['MACD'] - df['MACD_signal']
    
    # 3. EMA (20, 50)
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    
    # 4. Bollinger Bands (20, 2 std)
    sma20 = df['Close'].rolling(window=20).mean()
    std20 = df['Close'].rolling(window=20).std()
    df['BB_upper'] = sma20 + (std20 * 2)
    df['BB_lower'] = sma20 - (std20 * 2)
    df['BB_middle'] = sma20
    bb_range = (df['BB_upper'] - df['BB_lower'])
    df['BB_position'] = (df['Close'] - df['BB_lower']) / bb_range.replace(0, 1)
    df['BB_width'] = bb_range / df['BB_middle'].replace(0, 1)
    
    # 5. Volume SMA (20)
    df['Volume_SMA_20'] = df['Volume'].rolling(window=20).mean()
    df['Volume_ratio'] = df['Volume'] / df['Volume_SMA_20'].replace(0, 1)
    
    # 6. Volatility (rolling std)
    df['Volatility_20'] = df['Close'].rolling(window=20).std()
    df['Volatility_7'] = df['Close'].rolling(window=7).std()
    
    # Fill NaN values and handle Inf
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.ffill().bfill()
    
    # Replace any remaining NaN with 0 or reasonable defaults
    for col in df.columns:
        if df[col].isna().any():
            if col == 'Close' or 'Price' in col:
                close_mean = df['Close'].mean() if 'Close' in df.columns and not df['Close'].isna().all() else 0
                df[col] = df[col].ffill().bfill().fillna(close_mean)
            else:
                df[col] = df[col].fillna(0)
    
    # Clip extreme values for stability
    if 'RSI_14' in df.columns:
        df['RSI_14'] = df['RSI_14'].clip(0, 100)
    if 'BB_position' in df.columns:
        df['BB_position'] = df['BB_position'].clip(0, 1)
    
    return df


def _limit_df_years(df: pd.DataFrame, years: float) -> pd.DataFrame:
    if "Date" not in df.columns:
        return df
    last_date = pd.to_datetime(df["Date"].iloc[-1])
    cutoff = last_date - pd.DateOffset(years=years)
    return df[pd.to_datetime(df["Date"]) >= cutoff].reset_index(drop=True)


def _add_momentum_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add momentum and trend features for better multi-day forecasting."""
    df = df.copy()
    
    # Momentum features (price changes over different periods)
    df['momentum_1'] = df['Close'].pct_change(1).fillna(0)  # 1-day return
    df['momentum_3'] = df['Close'].pct_change(3).fillna(0)  # 3-day return
    df['momentum_7'] = df['Close'].pct_change(7).fillna(0)  # 7-day return
    df['momentum_14'] = df['Close'].pct_change(14).fillna(0)  # 14-day return
    
    # Price trend using rolling regression slope
    window = 7
    price_trend_7 = []
    for i in range(len(df)):
        if i >= window:
            window_prices = df['Close'].iloc[i-window:i+1].values
            if len(window_prices) > 1 and window_prices[-1] > 0:
                x = np.arange(len(window_prices))
                try:
                    coeffs = np.polyfit(x, window_prices, 1)
                    trend = coeffs[0] / window_prices[-1]  # Normalized trend
                    price_trend_7.append(trend)
                except:
                    price_trend_7.append(0.0)
            else:
                price_trend_7.append(0.0)
        else:
            price_trend_7.append(0.0)
    df['price_trend_7'] = price_trend_7
    
    # Simple trend using rolling mean differences
    df['sma_7'] = df['Close'].rolling(window=7).mean()
    df['sma_14'] = df['Close'].rolling(window=14).mean()
    df['trend_sma_diff'] = (df['sma_7'] - df['sma_14']) / df['Close'].replace(0, 1)
    
    # Volatility-adjusted momentum
    volatility_7 = df['Close'].rolling(window=7).std()
    df['momentum_vol_adj'] = df['momentum_7'] / volatility_7.replace(0, 1)
    
    # Additional momentum features
    df['price_change'] = df['Close'].diff().fillna(0)
    df['price_change_pct'] = df['momentum_1']
    
    # Fill NaN values
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.ffill().bfill().fillna(0)
    
    return df


def lin_reg_predict(df: pd.DataFrame, forecast_days: int = 7, lookback_years: float = 3.0, symbol: str = ""):
    """
    Linear regression with 1-day-ahead prediction using progressive forecasting.
    Uses walk-forward validation for accurate RMSE calculation.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    
    df = _limit_df_years(df, lookback_years)
    
    # Add technical features first
    df = compute_technical_features(df, symbol)
    
    # Add momentum and trend features
    df = _add_momentum_trend_features(df)
    
    # Add sentiment features if symbol provided
    if symbol:
        df = compute_sentiment_features(df, symbol)
    
    # Prepare data - NOW PREDICTING 1 DAY AHEAD (not forecast_days)
    df = df.copy()
    df["Close_next_day"] = df["Close"].shift(-1)  # Predict next day only
    
    # Build feature list - include momentum and trend features
    feature_cols = ["Close"]
    
    # Technical features
    tech_features = [
        "RSI_14",
        "MACD",
        "EMA_20",
        "BB_position",
        "Volume_ratio",
        "Volatility_20"
    ]
    
    # Momentum and trend features (better for multi-day forecasting)
    momentum_features = [
        "momentum_1",
        "momentum_3",
        "momentum_7",
        "price_trend_7",
        "trend_sma_diff",
        "momentum_vol_adj"
    ]
    
    # Add available features
    for feat in tech_features + momentum_features:
        if feat in df.columns:
            feature_cols.append(feat)
    
    # Add sentiment if available
    if "sentiment_polarity" in df.columns:
        feature_cols.extend(["sentiment_polarity", "sentiment_ma_7"])
    
    # Clean data: replace Inf/NaN with finite values
    df_new = df[feature_cols + ["Close_next_day"]].copy()
    
    # Replace infinite and NaN values
    for col in feature_cols:
        if col in df_new.columns:
            df_new[col] = df_new[col].replace([np.inf, -np.inf], np.nan)
            df_new[col] = df_new[col].ffill().bfill()
            if df_new[col].isna().any():
                col_mean = df_new[col].mean()
                if pd.isna(col_mean) or np.isinf(col_mean):
                    df_new[col] = df_new[col].fillna(0)
                else:
                    df_new[col] = df_new[col].fillna(col_mean)
    
    # Drop rows with any remaining NaN
    df_new = df_new.dropna()
    
    if len(df_new) < 50:
        today_price = float(df.iloc[-1]["Close"])
        return {
            "rmse": float('inf'),
            "mae_7d": float('inf'),
            "mae_30d": float('inf'),
            "mse_30d": float('inf'),
            "forecast": np.array([today_price] * forecast_days),
            "mean_level": today_price,
            "next_day_pred": today_price,
            "today_close": today_price,
            "y_test": np.array([]),
            "y_test_pred": np.array([]),
        }

    # Prepare data for walk-forward validation (like ARIMA)
    series = df_new["Close"].astype(float).values
    target = df_new["Close_next_day"].astype(float).values
    size = int(len(series) * 0.8)
    
    # Prepare features array
    X_all = np.array(df_new[feature_cols])
    mask = np.isfinite(X_all).all(axis=1) & np.isfinite(target)
    X_all = X_all[mask]
    target = target[mask]
    
    if len(X_all) < 50:
        today_price = float(df.iloc[-1]["Close"])
        return {
            "rmse": float('inf'),
            "mae_7d": float('inf'),
            "mae_30d": float('inf'),
            "mse_30d": float('inf'),
            "forecast": np.array([today_price] * forecast_days),
            "mean_level": today_price,
            "next_day_pred": today_price,
            "today_close": today_price,
            "y_test": np.array([]),
            "y_test_pred": np.array([]),
        }

    # Walk-forward validation (1-day-ahead prediction)
    train_size = int(len(X_all) * 0.8)
    X_train_base = X_all[:train_size]
    y_train_base = target[:train_size]
    
    # Scale features on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_base)
    
    # Train initial model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train_base)
    
    # Walk-forward prediction on test set
    test_preds = []
    test_actual = []
    history_X = list(X_all[:train_size])
    history_y = list(target[:train_size])
    
    for t in range(train_size, len(X_all)):
        # Predict next day
        X_test_scaled = scaler.transform(X_all[t:t+1])
        yhat = model.predict(X_test_scaled)[0]
        
        # Clip to reasonable range
        price_min = float(np.min(history_y))
        price_max = float(np.max(history_y))
        yhat = np.clip(yhat, price_min * 0.5, price_max * 2.0)
        yhat = max(yhat, 0.01)
        
        test_preds.append(yhat)
        test_actual.append(target[t])
        
        # Update history (like ARIMA does)
        history_X.append(X_all[t])
        history_y.append(target[t])
        
        # Retrain model periodically (every 20 days) for adaptability
        if len(history_X) > train_size and len(history_X) % 20 == 0:
            # Keep last train_size points for retraining
            X_retrain = np.array(history_X[-train_size:])
            y_retrain = np.array(history_y[-train_size:])
            X_retrain_scaled = scaler.fit_transform(X_retrain)
            model.fit(X_retrain_scaled, y_retrain)
    
    # Calculate metrics
    test_preds = np.array(test_preds)
    test_actual = np.array(test_actual)
    
    rmse = math.sqrt(mean_squared_error(test_actual, test_preds))
    
    # Calculate recent-window errors
    test_len = len(test_actual)
    mae_7d = float('inf')
    mae_30d = float('inf')
    mse_30d = float('inf')
    
    if test_len >= 7:
        mae_7d = mean_absolute_error(test_actual[-7:], test_preds[-7:])
    
    if test_len >= 30:
        mae_30d = mean_absolute_error(test_actual[-30:], test_preds[-30:])
        mse_30d = mean_squared_error(test_actual[-30:], test_preds[-30:])
    elif test_len >= 7:
        mae_30d = mae_7d
        mse_30d = mean_squared_error(test_actual, test_preds)

    # Progressive forecasting for next N days
    today_price = float(df.iloc[-1]["Close"])
    forecast = []
    
    # Get last known features
    last_features = df_new[feature_cols].iloc[-1:].copy()
    
    # Clean last features
    for col in feature_cols:
        if col in last_features.columns:
            val = last_features[col].iloc[0]
            if pd.isna(val) or np.isinf(val) or not np.isfinite(val):
                col_idx = feature_cols.index(col)
                if col_idx < len(X_all[0]):
                    col_data = X_all[:, col_idx]
                    valid_vals = col_data[np.isfinite(col_data)]
                    if len(valid_vals) > 0:
                        last_features[col] = np.median(valid_vals)
                    else:
                        last_features[col] = today_price if col == "Close" else 0
    
    # Progressive forecasting: predict day by day, updating features
    current_price = today_price
    current_features = last_features.copy()
    
    try:
        for day in range(forecast_days):
            # Update Close price with previous prediction (or current for day 0)
            if "Close" in feature_cols:
                current_features["Close"] = current_price
            
            # Update momentum features based on current price
            if day > 0 and "momentum_1" in feature_cols:
                prev_price = forecast[-1] if forecast else today_price
                current_features["momentum_1"] = (current_price - prev_price) / prev_price if prev_price > 0 else 0
            
            # Prepare features for prediction
            X_forecast = np.array(current_features[feature_cols]).reshape(1, -1)
            
            # Validate features
            for i in range(X_forecast.shape[1]):
                if not np.isfinite(X_forecast[0, i]):
                    col_idx = i
                    if col_idx < len(X_all[0]):
                        col_data = X_all[:, col_idx]
                        valid_vals = col_data[np.isfinite(col_data)]
                        replacement = np.median(valid_vals) if len(valid_vals) > 0 else 0
                        X_forecast[0, i] = replacement
            
            # Predict next day
            X_forecast_scaled = scaler.transform(X_forecast)
            next_price = model.predict(X_forecast_scaled)[0]
            
            # Clip to reasonable range (allow up to 10% change per day)
            next_price = np.clip(next_price, current_price * 0.9, current_price * 1.1)
            next_price = max(next_price, 0.01)
            
            forecast.append(next_price)
            current_price = next_price
            
            # Update features for next iteration (simplified - maintain trend)
            if "momentum_1" in feature_cols:
                if day == 0:
                    # Use actual recent momentum
                    recent_momentum = df_new["momentum_1"].iloc[-1] if "momentum_1" in df_new.columns else 0
                else:
                    recent_momentum = (forecast[-1] - forecast[-2]) / forecast[-2] if len(forecast) > 1 and forecast[-2] > 0 else 0
                current_features["momentum_1"] = recent_momentum
        
        forecast = np.array(forecast)
        
        # Final validation
        forecast = np.maximum(forecast, 0.01)
        forecast = np.clip(forecast, today_price * 0.5, today_price * 2.0)
        
    except Exception as e:
        # Fallback: use simple trend
        recent_prices = df["Close"].tail(10).values
        if len(recent_prices) >= 5:
            x = np.arange(len(recent_prices))
            coeffs = np.polyfit(x, recent_prices, 1)
            trend = coeffs[0]
            forecast = np.array([today_price + trend * (i+1) for i in range(forecast_days)])
            forecast = np.clip(forecast, today_price * 0.5, today_price * 2.0)
        else:
            forecast = np.array([today_price] * forecast_days)

    mean_level = forecast.mean()
    next_day_pred = float(forecast[0])

    return {
        "rmse": float(rmse),
        "mae_7d": float(mae_7d),
        "mae_30d": float(mae_30d),
        "mse_30d": float(mse_30d),
        "forecast": forecast,
        "mean_level": float(mean_level),
        "next_day_pred": next_day_pred,
        "today_close": float(df.iloc[-1]["Close"]),
        "y_test": test_actual,
        "y_test_pred": test_preds,
    }


def try_arima(df: pd.DataFrame, lookback_years: float = 2.0, symbol: str = ""):
    try:
        import matplotlib.pyplot as plt
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        from sklearn.metrics import mean_squared_error

        df2 = _limit_df_years(df, lookback_years)
        # Add sentiment features if symbol provided
        if symbol:
            df2 = compute_sentiment_features(df2, symbol)
        
        series = df2["Close"].astype(float).values
        size = int(len(series) * 0.8)
        train, test = series[:size], series[size:]
        
        # Use SARIMAX with sentiment if available, else fallback to ARIMA
        use_sentiment = symbol and "sentiment_polarity" in df2.columns
        exog_train = None
        exog_test = None
        if use_sentiment:
            exog_train = df2["sentiment_polarity"].values[:size].reshape(-1, 1)
            exog_test = df2["sentiment_polarity"].values[size:].reshape(-1, 1)

        history = list(train)
        exog_history = list(exog_train) if use_sentiment else None
        preds = []
        for t in range(len(test)):
            if use_sentiment and exog_history:
                try:
                    model = SARIMAX(history, exog=exog_history, order=(6, 1, 0))
                    model_fit = model.fit(disp=False)
                    # Forecast with last sentiment value
                    yhat = model_fit.forecast(steps=1, exog=exog_test[t:t+1] if t < len(exog_test) else exog_history[-1:])[0]
                except:
                    # Fallback to ARIMA if SARIMAX fails
                    model = ARIMA(history, order=(6, 1, 0))
                    model_fit = model.fit()
                    yhat = model_fit.forecast()[0]
            else:
                model = ARIMA(history, order=(6, 1, 0))
                model_fit = model.fit()
                yhat = model_fit.forecast()[0]
            preds.append(yhat)
            history.append(test[t])
            if use_sentiment and exog_history and t < len(exog_test):
                exog_history.append(exog_test[t])

        from sklearn.metrics import mean_absolute_error

        rmse = math.sqrt(mean_squared_error(test, preds))
        
        # Calculate recent-window errors
        test_len = len(test)
        mae_7d = float('inf')
        mae_30d = float('inf')
        mse_30d = float('inf')
        
        if test_len >= 7:
            test_recent_7 = test[-7:]
            pred_recent_7 = preds[-7:]
            mae_7d = mean_absolute_error(test_recent_7, pred_recent_7)
        
        if test_len >= 30:
            test_recent_30 = test[-30:]
            pred_recent_30 = preds[-30:]
            mae_30d = mean_absolute_error(test_recent_30, pred_recent_30)
            mse_30d = mean_squared_error(test_recent_30, pred_recent_30)
        elif test_len >= 7:
            mae_30d = mae_7d
            mse_30d = mean_squared_error(test, preds)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(test, label="Actual")
        ax.plot(preds, label="ARIMA Predicted")
        ax.legend(loc="best")
        # Don't display here - return figure to display in tabs

        return {
            "rmse": float(rmse),
            "mae_7d": float(mae_7d),
            "mae_30d": float(mae_30d),
            "mse_30d": float(mse_30d),
            "next_day_pred": float(preds[-1]),
            "figure": fig
        }
    except Exception as e:
        st.info(f"ARIMA not available: {e}")
        return None


def try_lstm(df: pd.DataFrame, lookback_years: float = 4.0, symbol: str = ""):
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import mean_squared_error
        from sklearn.preprocessing import MinMaxScaler
        from keras.models import Sequential
        from keras.layers import Dense, Dropout, LSTM

        df2 = _limit_df_years(df, lookback_years)
        # Add sentiment features if symbol provided
        if symbol:
            df2 = compute_sentiment_features(df2, symbol)
        
        dataset_train = df2.iloc[0 : int(0.8 * len(df2)), :]
        dataset_test = df2.iloc[int(0.8 * len(df2)) :, :]

        # Use Close and sentiment as features
        use_sentiment = symbol and "sentiment_polarity" in df2.columns
        if use_sentiment:
            training_set = df2[["Close", "sentiment_polarity"]].values
            n_features = 2
        else:
            training_set = df2.iloc[:, 4:5].values  # Close only
            n_features = 1
        
        sc = MinMaxScaler(feature_range=(0, 1))
        training_set_scaled = sc.fit_transform(training_set)

        X_train, y_train = [], []
        for i in range(7, len(training_set_scaled)):
            X_train.append(training_set_scaled[i - 7 : i, :])
            y_train.append(training_set_scaled[i, 0])  # predict Close (first column)
        X_train, y_train = np.array(X_train), np.array(y_train)
        
        # Forecast input: last 7 days
        X_forecast = np.array([training_set_scaled[-7:, :]])
        
        # Reshape for LSTM: (samples, timesteps, features)
        X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], n_features))
        X_forecast = np.reshape(X_forecast, (1, X_forecast.shape[1], n_features))

        model = Sequential()
        model.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], n_features)))
        model.add(Dropout(0.1))
        model.add(LSTM(units=50, return_sequences=True))
        model.add(Dropout(0.1))
        model.add(LSTM(units=50, return_sequences=True))
        model.add(Dropout(0.1))
        model.add(LSTM(units=50))
        model.add(Dropout(0.1))
        model.add(Dense(units=1))
        model.compile(optimizer="adam", loss="mean_squared_error")
        model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

        real_stock_price = dataset_test.iloc[:, 4:5].values
        dataset_total = pd.concat((dataset_train["Close"], dataset_test["Close"]), axis=0)
        testing_set = dataset_total[len(dataset_total) - len(dataset_test) - 7 :].values
        testing_set = testing_set.reshape(-1, 1)
        
        if use_sentiment:
            # For test, need both Close and sentiment
            train_len = len(dataset_train)
            test_sent = df2["sentiment_polarity"].values[train_len - 7:train_len + len(dataset_test)]
            test_data = np.column_stack([testing_set.reshape(-1), test_sent])
            testing_set_scaled = sc.transform(test_data)
        else:
            testing_set_scaled = sc.transform(testing_set)

        X_test = []
        for i in range(7, len(testing_set_scaled)):
            X_test.append(testing_set_scaled[i - 7 : i, :])
        X_test = np.array(X_test)
        X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], n_features))

        predicted_stock_price = model.predict(X_test, verbose=0)
        # Inverse transform only Close column
        predicted_close = np.column_stack([predicted_stock_price, np.zeros((len(predicted_stock_price), n_features-1))])
        predicted_stock_price = sc.inverse_transform(predicted_close)[:, 0:1]

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(real_stock_price, label="Actual")
        ax.plot(predicted_stock_price, label="LSTM Predicted")
        ax.legend(loc="best")
        # Don't display here - return figure to display in tabs

        from sklearn.metrics import mean_absolute_error

        error_lstm = math.sqrt(mean_squared_error(real_stock_price, predicted_stock_price))
        
        # Calculate recent-window errors
        test_len = len(real_stock_price)
        mae_7d = float('inf')
        mae_30d = float('inf')
        mse_30d = float('inf')
        
        if test_len >= 7:
            real_recent_7 = real_stock_price[-7:].reshape(-1)
            pred_recent_7 = predicted_stock_price[-7:].reshape(-1)
            mae_7d = mean_absolute_error(real_recent_7, pred_recent_7)
        
        if test_len >= 30:
            real_recent_30 = real_stock_price[-30:].reshape(-1)
            pred_recent_30 = predicted_stock_price[-30:].reshape(-1)
            mae_30d = mean_absolute_error(real_recent_30, pred_recent_30)
            mse_30d = mean_squared_error(real_recent_30, pred_recent_30)
        elif test_len >= 7:
            mae_30d = mae_7d
            mse_30d = mean_squared_error(real_stock_price, predicted_stock_price)
        
        forecasted = model.predict(X_forecast, verbose=0)
        forecasted_close = np.column_stack([forecasted, np.zeros((len(forecasted), n_features-1))])
        forecasted = sc.inverse_transform(forecasted_close)[:, 0:1]
        next_day_pred = float(forecasted[0, 0])

        return {
            "rmse": float(error_lstm),
            "mae_7d": float(mae_7d),
            "mae_30d": float(mae_30d),
            "mse_30d": float(mse_30d),
            "next_day_pred": next_day_pred,
            "figure": fig
        }
    except Exception as e:
        st.info(f"LSTM not available: {e}")
        return None


def walk_forward_average_rmse(
    df: pd.DataFrame,
    evaluator_fn,
    lookback_years: float,
    symbol: str = "",
    min_splits: int = 3
) -> float:
    """
    Slide a time window forward and compute RMSE on each window using evaluator_fn,
    which should be one of: lin_reg_predict, try_arima, try_lstm.
    Returns the average RMSE across windows.
    """
    # Use limited df first to the max required lookback
    df_lb = _limit_df_years(df, lookback_years)
    n = len(df_lb)
    if n < 100:
        # too short to evaluate meaningfully
        res = evaluator_fn(df, lookback_years=lookback_years, symbol=symbol)
        return float(res["rmse"]) if res and "rmse" in res else float("nan")

    # Define sliding parameters as fractions of the limited window
    window_len = int(n * 0.8)  # training window for inner split inside evaluator
    step = max(1, int(n * 0.05))  # 5% forward each time
    rmses: List[float] = []

    start = 0
    while start + window_len <= n and len(rmses) < 12:  # cap to 12 windows
        sub_df = df_lb.iloc[start : start + window_len].reset_index(drop=True)
        try:
            res = evaluator_fn(sub_df, lookback_years=lookback_years, symbol=symbol)
            if res and "rmse" in res and isinstance(res["rmse"], (int, float)):
                rmses.append(float(res["rmse"]))
        except Exception:
            pass
        start += step

    if not rmses:
        res = evaluator_fn(df, lookback_years=lookback_years, symbol=symbol)
        return float(res["rmse"]) if res and "rmse" in res else float("nan")
    return float(np.mean(rmses))




def generate_pdf_report(symbol: str, df: pd.DataFrame, lr: dict, arima_res: dict, 
                       lstm_res: dict, news_result: dict, fusion: dict, 
                       model_mean_next: float, today_close: float, 
                       pred_magnitude: float, model_agreement: float) -> bytes:
    """Generate a comprehensive PDF report with all analysis results."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
        from io import BytesIO
        
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
        story = []
        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1f77b4'),
            spaceAfter=30,
            alignment=TA_CENTER
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#2c3e50'),
            spaceAfter=12,
            spaceBefore=20
        )
        
        # Header
        story.append(Paragraph("TICKERLYTICS ANALYSIS REPORT", title_style))
        story.append(Spacer(1, 0.2*inch))
        
        # Report metadata
        latest = df.iloc[-1]
        report_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # Handle date formatting - ensure we get a scalar value
        current_date_val = latest['Date']
        # Convert to scalar if it's a Series
        if isinstance(current_date_val, pd.Series):
            current_date_val = current_date_val.iloc[0]
        # Convert to Timestamp if needed, then format
        if isinstance(current_date_val, pd.Timestamp):
            current_date_str = current_date_val.strftime("%Y-%m-%d")
        else:
            current_date_str = pd.to_datetime(str(current_date_val)).strftime("%Y-%m-%d")
        
        metadata_data = [
            ['Ticker Symbol', symbol.upper()],
            ['Report Generated', report_date],
            ['Current Date', current_date_str],
            ['Current Price', f"${float(latest['Close']):.2f}"]
        ]
        metadata_table = Table(metadata_data, colWidths=[2*inch, 3*inch])
        metadata_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f0f0f0')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
        ]))
        story.append(metadata_table)
        story.append(Spacer(1, 0.3*inch))
        
        # 1. Overview Section
        story.append(Paragraph("1. OVERVIEW", heading_style))
        ohlcv_data = [
            ['Metric', 'Value'],
            ['Open', f"${float(latest['Open']):.2f}"],
            ['High', f"${float(latest['High']):.2f}"],
            ['Low', f"${float(latest['Low']):.2f}"],
            ['Close', f"${float(latest['Close']):.2f}"],
            ['Volume', f"{int(latest['Volume']):,}"]
        ]
        ohlcv_table = Table(ohlcv_data, colWidths=[2*inch, 2*inch])
        ohlcv_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(ohlcv_table)
        story.append(Spacer(1, 0.2*inch))
        
        # 2. Model Predictions Section
        story.append(Paragraph("2. MODEL PREDICTIONS", heading_style))
        model_data = [['Model', 'RMSE', 'Next Day Prediction']]
        model_data.append(['Linear Regression', f"{lr['rmse']:.2f}", f"${lr['forecast'][0]:.2f}"])
        if arima_res:
            model_data.append(['ARIMA', f"{arima_res['rmse']:.2f}", f"${arima_res['next_day_pred']:.2f}"])
        if lstm_res:
            model_data.append(['LSTM', f"{lstm_res['rmse']:.2f}", f"${lstm_res['next_day_pred']:.2f}"])
        model_data.append(['Weighted Average', '-', f"${model_mean_next:.2f}"])
        
        model_table = Table(model_data, colWidths=[2.5*inch, 1.5*inch, 2*inch])
        model_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2ecc71')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#ecf0f1'))
        ]))
        story.append(model_table)
        story.append(Spacer(1, 0.2*inch))
        
        # 7-Day Forecast
        story.append(Paragraph("7-Day Forecast (Linear Regression)", styles['Heading3']))
        forecast_data = [['Day', 'Predicted Price']]
        for i, pred in enumerate(lr['forecast'], 1):
            forecast_data.append([f"Day {i}", f"${pred:.2f}"])
        forecast_table = Table(forecast_data, colWidths=[1.5*inch, 2*inch])
        forecast_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#9b59b6')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(forecast_table)
        story.append(Spacer(1, 0.3*inch))
        
        # 3. News Sentiment Section
        if news_result and news_result.get('polarity') is not None:
            story.append(Paragraph("3. NEWS SENTIMENT ANALYSIS", heading_style))
            sentiment_data = [
                ['Metric', 'Value'],
                ['Overall Polarity', f"{news_result['polarity']:.3f}"],
                ['Overall Sentiment', news_result.get('overall', 'N/A')],
                ['Positive Headlines', str(news_result.get('pos', 0))],
                ['Negative Headlines', str(news_result.get('neg', 0))],
                ['Neutral Headlines', str(news_result.get('neutral', 0))]
            ]
            sentiment_table = Table(sentiment_data, colWidths=[2.5*inch, 2.5*inch])
            sentiment_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e74c3c')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
                ('TOPPADDING', (0, 0), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(sentiment_table)
            story.append(Spacer(1, 0.3*inch))
        
        # 4. Final Recommendation Section
        story.append(Paragraph("4. FINAL RECOMMENDATION", heading_style))
        rec_color = colors.HexColor('#27ae60') if fusion['decision'] == 'BUY' else (colors.HexColor('#e74c3c') if fusion['decision'] == 'SELL' else colors.HexColor('#f39c12'))
        model_signal_val = 1.0 if (model_mean_next - today_close) > 0 else (-1.0 if (model_mean_next - today_close) < 0 else 0.0)
        rec_data = [
            ['Decision', fusion['decision']],
            ['Trend', fusion['idea']],
            ['Confidence', fusion['confidence_label']],
            ['Fused Score', f"{fusion['fused_score']:+.2f}"],
            ['Model Signal', f"{model_signal_val:+.0f}"],
            ['News Signal', f"{fusion['news_signal']:+.0f}"],
            ['Prediction Magnitude', f"{pred_magnitude*100:.2f}%"],
            ['Model Agreement', f"{model_agreement*100:.1f}%"]
        ]
        rec_table = Table(rec_data, colWidths=[2.5*inch, 2.5*inch])
        rec_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), rec_color),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(rec_table)
        story.append(Spacer(1, 0.2*inch))
        
        # Rationale
        story.append(Paragraph("Rationale:", styles['Heading3']))
        rationale_text = (
            f"Model mean next-day price: ${model_mean_next:.2f} vs today ${today_close:.2f}. "
            f"Models signal: {model_signal_val:+.0f}, News signal: {fusion['news_signal']:+.0f}. "
            f"Weighted score (70% models / 30% news): {fusion['fused_score']:+.2f}. "
            f"Prediction magnitude: {pred_magnitude*100:.2f}%, Model agreement: {model_agreement*100:.1f}%."
        )
        story.append(Paragraph(rationale_text, styles['Normal']))
        
        # Build PDF
        doc.build(story)
        buffer.seek(0)
        return buffer.getvalue()
    except Exception as e:
        st.error(f"Error generating PDF: {e}")
        return None


def analyze_yf_news_sentiment(symbol: str, max_items: int = 20):
    try:
        import matplotlib.pyplot as plt
        from textblob import TextBlob
        import feedparser
        import re

        # Always use Yahoo Finance RSS for consistent headlines across regions
        def fetch_rss(symbol_candidate: str) -> List[Dict[str, Any]]:
            rss_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol_candidate}&lang=en-US&region=US"
            feed = feedparser.parse(rss_url)
            rows_rss = []
            for entry in feed.entries[:max_items]:
                rows_rss.append({
                    "title": entry.get("title", ""),
                    "summary": entry.get("summary", ""),
                    "link": entry.get("link", ""),
                    "publisher": "Yahoo Finance RSS"
                })
            return rows_rss

        # Try full symbol, then base symbol (strip suffix like .JK, .NS, .L)
        news: List[Dict[str, Any]] = []
        candidates = [symbol]
        base = re.split(r"[\\.-]", symbol)[0] if symbol else symbol
        if base and base not in candidates:
            candidates.append(base)
        for cand in candidates:
            rss_items = fetch_rss(cand)
            if rss_items:
                news = rss_items
                break

        if not news:
            return {"items": [], "polarity": 0.0, "pos": 0, "neg": 0, "neutral": 0, "overall": "No News"}

        # Normalize fields and compute polarity on headlines (and snippet if present)
        rows = []
        pos = neg = 0
        total_polarity = 0.0
        for item in news[:max_items]:
            title = item.get("title", "") if isinstance(item, dict) else ""
            summary = item.get("summary", "") or item.get("content", "") if isinstance(item, dict) else ""
            url = (item.get("link") or item.get("url")) if isinstance(item, dict) else ""
            source = (item.get("publisher") or item.get("provider")) if isinstance(item, dict) else "Yahoo Finance"

            text = f"{title}. {summary}" if summary else title
            blob = TextBlob(text)
            polarity = sum(s.sentiment.polarity for s in blob.sentences) if blob.sentences else blob.sentiment.polarity

            if polarity > 0:
                pos += 1
            elif polarity < 0:
                neg += 1
            total_polarity += polarity

            rows.append({"title": title, "source": source, "polarity": polarity, "url": url})

        neutral = max(0, len(rows) - pos - neg)
        avg_polarity = total_polarity / max(1, len(rows))
        overall = "Overall Positive" if avg_polarity > 0 else ("Overall Negative" if avg_polarity < 0 else "Neutral")

        # Pie chart
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie([pos, neg, neutral], labels=["Positive", "Negative", "Neutral"], autopct="%1.1f%%", startangle=90)
        ax.axis("equal")
        st.pyplot(fig)

        # Headlines table
        df_news = pd.DataFrame(rows)
        if not df_news.empty:
            df_news = df_news.sort_values(by="polarity", ascending=False)
            st.dataframe(df_news[["title", "source", "polarity", "url"]], width='stretch', hide_index=True)

        return {"items": rows, "polarity": float(avg_polarity), "pos": pos, "neg": neg, "neutral": neutral, "overall": overall}
    except Exception as e:
        st.info(f"yfinance news sentiment unavailable: {e}")
        return None


def fetch_live_news_pulse(symbol: str, max_items: int = 6) -> Dict[str, Any]:
    """
    Lightweight helper that grabs the freshest Yahoo headlines for the ticker,
    computes their aggregate polarity, and returns metadata for the live pulse panel.
    """
    try:
        from textblob import TextBlob
        import feedparser
        import re

        base = re.split(r"[\\.-]", symbol)[0] if symbol else symbol
        rss_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={base}&lang=en-US&region=US"
        feed = feedparser.parse(rss_url)
        entries = feed.entries[:max_items]
        if not entries:
            return {}

        rows = []
        total = 0.0
        pos = neg = 0
        for entry in entries:
            title = entry.get("title", "")
            summary = entry.get("summary", "")
            snippet = f"{title}. {summary}" if summary else title
            blob = TextBlob(snippet)
            polarity = float(blob.sentiment.polarity)
            if polarity > 0:
                pos += 1
            elif polarity < 0:
                neg += 1
            rows.append(
                {
                    "headline": title,
                    "polarity": polarity,
                    "source": entry.get("publisher", "Yahoo Finance RSS") or "Yahoo Finance RSS",
                    "link": entry.get("link", ""),
                }
            )
            total += polarity

        neutral = max(0, len(rows) - pos - neg)
        avg = total / max(1, len(rows))
        return {
            "timestamp": datetime.utcnow(),
            "avg_polarity": avg,
            "pos": pos,
            "neg": neg,
            "neutral": neutral,
            "items": rows,
        }
    except Exception as exc:
        st.warning(f"Live pulse unavailable: {exc}")
        return {}


def main():
    st.set_page_config(page_title="Tickerlytics", page_icon="📊", layout="wide")
    # Minimal custom styling
    st.markdown(
        """
        <style>
        .tl-header { font-size: 28px; font-weight: 700; margin: 0 0 4px 0; }
        .tl-sub { color: #6b7280; margin-bottom: 20px; }
        .tl-card {
          background: #0e1117; border: 1px solid #1f2937; border-radius: 10px;
          padding: 16px; box-shadow: 0 0 0 1px rgba(255,255,255,0.02) inset;
        }
        .tl-metric { font-size: 14px; color: #9ca3af; margin-bottom: 2px; }
        .tl-value { font-size: 22px; font-weight: 700; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="tl-header">Tickerlytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="tl-sub">Forecasts, sentiment and fused recommendations for any ticker.</div>', unsafe_allow_html=True)

    # Manage prediction session state so other buttons don't reset the page
    if "predicted" not in st.session_state:
        st.session_state.predicted = False
    if "current_symbol" not in st.session_state:
        st.session_state.current_symbol = ""

    # Inputs in sidebar
    with st.sidebar:
        st.markdown("### Ticker")
        symbol = st.text_input("Symbol", value="AAPL")
        st.markdown("### Actions")
        predict_clicked = st.button("Predict", use_container_width=True, key="predict_btn")
    
        # Export button (only enabled after predictions are made)
        export_enabled = st.session_state.get("predicted", False)
        export_clicked = st.button("Export Report", use_container_width=True, key="export_btn", disabled=not export_enabled)
        if not export_enabled:
            st.caption("⚠️ Run predictions first to export report")
        
        #st.caption("Tip: Run walk-forward evaluation in the Evaluation tab for time-robust errors.")

    # Reset state if the symbol changed
    if st.session_state.current_symbol and st.session_state.current_symbol != symbol:
        st.session_state.predicted = False
        # also reset any stored news result for old symbol
        if "news_result" in st.session_state:
            st.session_state.news_result = None
    if predict_clicked:
        st.session_state.predicted = True
        st.session_state.current_symbol = symbol

    if not st.session_state.predicted:
        st.info("Enter a ticker and click Predict.")
        return

    try:
        df = fetch_history(symbol)
    except Exception as e:
        st.error(f"Failed to fetch data: {e}")
        return

    # Precompute model predictions for reuse across tabs
    lr = lin_reg_predict(df, lookback_years=3.0, symbol=symbol)
    arima_res = try_arima(df, lookback_years=2.0, symbol=symbol)
    lstm_res = try_lstm(df, lookback_years=4.0, symbol=symbol)

    # Prepare fused recommendation with improved ensemble weighting
    today_close = lr["today_close"]
    
    # Helper function for softmax normalization
    def softmax(x):
        exp_x = np.exp(x - np.max(x))  # Subtract max for numerical stability
        return exp_x / exp_x.sum()
    
    # Collect model results with all metrics
    model_components = []
    
    # Linear Regression
    if isinstance(lr.get("forecast", [])[0], (int, float)) and not np.isinf(lr.get("rmse", float('inf'))):
        model_components.append({
            "name": "LR",
            "pred": lr["forecast"][0],
            "rmse": lr.get("rmse", float('inf')),
            "mae_7d": lr.get("mae_7d", float('inf')),
            "mae_30d": lr.get("mae_30d", float('inf')),
            "mse_30d": lr.get("mse_30d", float('inf'))
        })
    
    # ARIMA
    if arima_res and isinstance(arima_res.get("next_day_pred", None), (int, float)) and not np.isinf(arima_res.get("rmse", float('inf'))):
        model_components.append({
            "name": "ARIMA",
            "pred": arima_res["next_day_pred"],
            "rmse": arima_res.get("rmse", float('inf')),
            "mae_7d": arima_res.get("mae_7d", float('inf')),
            "mae_30d": arima_res.get("mae_30d", float('inf')),
            "mse_30d": arima_res.get("mse_30d", float('inf'))
        })
    
    # LSTM
    if lstm_res and isinstance(lstm_res.get("next_day_pred", None), (int, float)) and not np.isinf(lstm_res.get("rmse", float('inf'))):
        model_components.append({
            "name": "LSTM",
            "pred": lstm_res["next_day_pred"],
            "rmse": lstm_res.get("rmse", float('inf')),
            "mae_7d": lstm_res.get("mae_7d", float('inf')),
            "mae_30d": lstm_res.get("mae_30d", float('inf')),
            "mse_30d": lstm_res.get("mse_30d", float('inf'))
        })
    
    if not model_components:
        model_mean_next = today_close
        model_signal = 0.0
        pred_magnitude = 0.0
        model_agreement = 0.0
    else:
        # Dynamic model dropping - exclude models with poor performance
        # Thresholds: RMSE > 3x median, or MAE_30d > 3x median, or outlier predictions
        valid_models = []
        if len(model_components) > 0:
            rmses = [m["rmse"] for m in model_components if not np.isinf(m["rmse"])]
            mae_30ds = [m["mae_30d"] for m in model_components if not np.isinf(m["mae_30d"])]
            preds = [m["pred"] for m in model_components]
            
            median_rmse = np.median(rmses) if rmses else float('inf')
            median_mae_30d = np.median(mae_30ds) if mae_30ds else float('inf')
            pred_median = np.median(preds) if preds else today_close
            pred_iqr = np.percentile(preds, 75) - np.percentile(preds, 25) if len(preds) > 1 else abs(pred_median - today_close)
            
            rmse_threshold = median_rmse * 3.0 if not np.isinf(median_rmse) else float('inf')
            mae_threshold = median_mae_30d * 3.0 if not np.isinf(median_mae_30d) else float('inf')
            outlier_threshold = 3.0 * pred_iqr if pred_iqr > 0 else abs(pred_median) * 0.5
            
            for m in model_components:
                exclude = False
                # Check RMSE threshold
                if not np.isinf(m["rmse"]) and m["rmse"] > rmse_threshold:
                    exclude = True
                # Check MAE_30d threshold
                if not np.isinf(m["mae_30d"]) and m["mae_30d"] > mae_threshold:
                    exclude = True
                # Check for outlier predictions (too far from median)
                if abs(m["pred"] - pred_median) > outlier_threshold:
                    exclude = True
                
                if not exclude:
                    valid_models.append(m)
        
        # If all models were dropped, use all models
        if not valid_models:
            valid_models = model_components
        
        # Calculate weights using: weight = 1 / (RMSE × MAE_30d)
        # Use softmax for normalization
        weights_raw = []
        for m in valid_models:
            rmse_val = max(m["rmse"], 1e-6) if not np.isinf(m["rmse"]) else 1e6
            mae_30d_val = max(m["mae_30d"], 1e-6) if not np.isinf(m["mae_30d"]) else 1e6
            # Combined error metric
            combined_error = rmse_val * mae_30d_val
            # Inverse (lower error = higher weight)
            weight = 1.0 / combined_error
            weights_raw.append(weight)
        
        # Normalize with softmax (using negative errors for softmax)
        if weights_raw:
            # Convert to logits (negative errors for softmax)
            errors = [1.0 / w for w in weights_raw]  # Convert back to errors
            normalized_errors = np.array(errors)
            # Use softmax on negative errors (lower error = higher probability)
            norm_weights = softmax(-normalized_errors)
            
            model_preds = [m["pred"] for m in valid_models]
            model_mean_next = float(np.sum([p * w for p, w in zip(model_preds, norm_weights)]))
        else:
            model_mean_next = today_close
            norm_weights = []
        
        pct_diff = (model_mean_next - today_close) / max(today_close, 1e-6)
        # Scale model signal so that +/-2% price change maps to +/-1 signal strength
        signal_band = 0.02
        model_signal = float(np.clip(pct_diff / signal_band, -1.0, 1.0))
        pred_magnitude = abs(pct_diff)
        
        if len(valid_models) > 1:
            pred_std = float(np.std([m["pred"] for m in valid_models]))
            pred_mean_abs = float(np.mean([abs(m["pred"] - today_close) for m in valid_models]))
            model_agreement = max(0.0, min(1.0, 1.0 - (pred_std / pred_mean_abs))) if pred_mean_abs > 1e-6 else 0.5
        else:
            model_agreement = 1.0

    # Helper to compute fused recommendation given a news polarity
    def fused_recommendation(news_polarity: float):
        news_signal = 1.0 if news_polarity > 0 else (-1.0 if news_polarity < 0 else 0.0)
        w_models, w_news = 0.7, 0.3
        fused_score = w_models * model_signal + w_news * news_signal
        eps = 0.15
        if fused_score > eps:
            decision, idea = "BUY", "RISE"
        elif fused_score < -eps:
            decision, idea = "SELL", "FALL"
        else:
            decision, idea = "HOLD", "SIDEWAYS"
        magnitude_score = min(1.0, pred_magnitude / 0.05)
        confidence_raw = 0.6 * magnitude_score + 0.4 * model_agreement
        if confidence_raw >= 0.75:
            confidence_label = "High Confidence"
        elif confidence_raw >= 0.5:
            confidence_label = "Moderate Confidence"
        elif confidence_raw >= 0.25:
            confidence_label = "Low Confidence"
        else:
            confidence_label = "Very Low Confidence"
        return {
            "decision": decision,
            "idea": idea,
            "confidence_label": confidence_label,
            "fused_score": fused_score,
            "news_signal": news_signal,
            "w_models": w_models,
            "w_news": w_news,
            "eps": eps
        }

    # Handle export button click
    if export_clicked:
        # Get current news result if available
        active_news_result = st.session_state.get("news_result", None)
        if active_news_result is None:
            active_news_result = {"polarity": 0.0, "overall": "Not Analyzed", "pos": 0, "neg": 0, "neutral": 0}
        
        # Get fusion result
        active_news_polarity = float(active_news_result.get("polarity", 0.0)) if isinstance(active_news_result, dict) else 0.0
        fusion = fused_recommendation(active_news_polarity)
        
        # Generate PDF
        with st.spinner("Generating PDF report..."):
            pdf_bytes = generate_pdf_report(
                symbol=symbol,
                df=df,
                lr=lr,
                arima_res=arima_res,
                lstm_res=lstm_res,
                news_result=active_news_result if isinstance(active_news_result, dict) else None,
                fusion=fusion,
                model_mean_next=model_mean_next,
                today_close=today_close,
                pred_magnitude=pred_magnitude,
                model_agreement=model_agreement
            )
        
        if pdf_bytes:
            filename = f"Tickerlytics_Report_{symbol.upper()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            st.download_button(
                label="📥 Download PDF Report",
                data=pdf_bytes,
                file_name=filename,
                mime="application/pdf",
                key="download_pdf_btn"
            )
            st.success(f"✅ Report generated! Click the download button above to save it.")
        else:
            st.error("❌ Failed to generate PDF report. Please try again.")

    # Main tabs
    tab_overview, tab_models, tab_news, tab_eval, tab_about = st.tabs(["Overview", "Models", "News", "Evaluation", "About"])

    # Models tab (display stored predictions)
    with tab_models:
        st.subheader("Predictions (Next 7 Days)")
    
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="tl-card"><div class="tl-metric">Linear Regression RMSE</div><div class="tl-value">'
                        f'{lr["rmse"]:.2f}</div><div class="tl-metric">Next Day</div><div class="tl-value">{lr["forecast"][0]:.2f}</div></div>', unsafe_allow_html=True)
        with c2:
            if arima_res:
                st.markdown('<div class="tl-card"><div class="tl-metric">ARIMA RMSE</div><div class="tl-value">'
                            f'{arima_res["rmse"]:.2f}</div><div class="tl-metric">Next Day</div><div class="tl-value">{arima_res["next_day_pred"]:.2f}</div></div>', unsafe_allow_html=True)
            else:
                st.info("ARIMA Unavailable")
        with c3:
            if lstm_res:
                st.markdown('<div class="tl-card"><div class="tl-metric">LSTM RMSE</div><div class="tl-value">'
                            f'{lstm_res["rmse"]:.2f}</div><div class="tl-metric">Next Day</div><div class="tl-value">{lstm_res["next_day_pred"]:.2f}</div></div>', unsafe_allow_html=True)
            else:
                st.info("LSTM Unavailable")
        st.markdown("#### Linear Regression Forecast (7 days)")
        st.dataframe(pd.DataFrame({"Day": list(range(1, 8)), "Predicted Close": lr["forecast"]}).set_index("Day"), width='stretch')
        
        # Display ARIMA visualization if available
        if arima_res and "figure" in arima_res:
            st.markdown("#### ARIMA Model Visualization")
            st.pyplot(arima_res["figure"])
        
        # Display LSTM visualization if available
        if lstm_res and "figure" in lstm_res:
            st.markdown("#### LSTM Model Visualization")
            st.pyplot(lstm_res["figure"])

    with tab_overview:
        st.subheader(f"{symbol.upper()} Snapshot")
        latest = df.iloc[-1]
        close_val = float(latest["Close"])
        open_val = float(latest["Open"])
        high_val = float(latest["High"])
        low_val = float(latest["Low"])
        vol_val = int(latest["Volume"])
        st.markdown(
            '<div class="tl-card">'
            f'<div class="tl-metric">Ticker</div><div class="tl-value">{symbol.upper()}</div>'
            f'<div class="tl-metric" style="margin-top:12px;">Close</div><div class="tl-value">{close_val:.2f}</div>'
            '</div>',
            unsafe_allow_html=True
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Open", f"{open_val:.2f}")
        c2.metric("High", f"{high_val:.2f}")
        c3.metric("Low", f"{low_val:.2f}")
        c4.metric("Volume", f"{vol_val:,}")
        

    # News (RSS sentiment)
    with tab_news:
        st.subheader("Latest News Sentiment (Yahoo Finance RSS)")
        if "news_result" not in st.session_state:
            st.session_state.news_result = None
            st.session_state.news_symbol = None
        max_items = st.slider("Headlines to analyze", min_value=5, max_value=50, value=20, step=5, key="news_items_slider")
        run_news = st.button("Analyze News Sentiment", key="analyze_news_btn")
        # Clear stored result if symbol changed
        if st.session_state.news_symbol != symbol:
            st.session_state.news_result = None
            st.session_state.news_symbol = symbol
        if run_news:
            st.session_state.news_result = analyze_yf_news_sentiment(symbol, max_items=max_items)
        if st.session_state.news_result:
            nres = st.session_state.news_result
            npol = nres["polarity"]
            st.write(f"Overall: {nres['overall']} (avg polarity: {npol:.3f})")
            st.write(f"Counts — Positive: {nres['pos']}, Negative: {nres['neg']}, Neutral: {nres['neutral']}")
        st.markdown("---")
        st.subheader("Live News Pulse")
        if "news_pulse_symbol" not in st.session_state or st.session_state.news_pulse_symbol != symbol:
            st.session_state.news_pulse_symbol = symbol
            st.session_state.news_pulse_history = []
            st.session_state.news_pulse_last_fetch = None
        if "news_pulse_history" not in st.session_state:
            st.session_state.news_pulse_history = []
        pulse_interval = st.slider(
            "Pulse frequency (seconds)",
            min_value=15,
            max_value=120,
            value=45,
            step=5,
            key="pulse_interval_slider",
        )
        auto_pulse = st.toggle(
            "Auto-refresh pulse",
            value=st.session_state.get("news_pulse_enabled", False),
            help="When enabled, the pulse panel wakes up on a timer and checks for new headlines.",
            key="pulse_auto_toggle",
        )
        st.session_state.news_pulse_enabled = auto_pulse
        pulse_now = st.button("Pulse now", key="pulse_now_btn")

        def _record_pulse():
            pulse = fetch_live_news_pulse(symbol, max_items=6)
            if pulse:
                st.session_state.news_pulse_history.append(pulse)
                st.session_state.news_pulse_history = st.session_state.news_pulse_history[-20:]
                st.session_state.news_pulse_last_fetch = pulse["timestamp"]
                st.session_state.live_pulse_latest = pulse
                return pulse
            return None

        now_utc = datetime.utcnow()
        last_fetch = st.session_state.get("news_pulse_last_fetch")
        should_fetch = pulse_now
        if auto_pulse:
            if st_autorefresh:
                st_autorefresh(interval=int(pulse_interval * 1000), key=f"news_pulse_autorefresh_{symbol}")
            else:
                st.info("`streamlit-autorefresh` not installed — pulse will refresh when you interact with the page.")
            if not last_fetch or (now_utc - last_fetch).total_seconds() >= pulse_interval:
                should_fetch = True
        if should_fetch:
            _record_pulse()

        pulse_history = st.session_state.get("news_pulse_history", [])
        if pulse_history:
            latest_pulse = pulse_history[-1]
            prev_val = pulse_history[-2]["avg_polarity"] if len(pulse_history) > 1 else 0.0
            st.metric(
                "Live sentiment",
                f"{latest_pulse['avg_polarity']:.3f}",
                f"{(latest_pulse['avg_polarity'] - prev_val):+.3f} vs last pulse",
            )
            st.caption(
                f"Positive: {latest_pulse['pos']} | Negative: {latest_pulse['neg']} | Neutral: {latest_pulse['neutral']}"
            )
            headline_df = pd.DataFrame(latest_pulse["items"])
            if not headline_df.empty:
                headline_df = headline_df[["headline", "polarity", "source", "link"]]
                st.dataframe(headline_df, width='stretch', hide_index=True)

            pulse_df = pd.DataFrame(pulse_history)
            pulse_df["timestamp"] = pd.to_datetime(pulse_df["timestamp"])
            pulse_df["model_drift"] = 0.0
            if len(pulse_df) >= 2:
                # Map price trajectory (today -> fused next-day mean) to sentiment scale for side-by-side context
                price_line = np.linspace(today_close, model_mean_next, len(pulse_df))
                pulse_df["model_drift"] = (price_line - today_close) / max(today_close, 1e-6)
            display_df = pulse_df.rename(columns={"avg_polarity": "Live Sentiment", "model_drift": "Model Drift"})
            melted = display_df.melt(id_vars=["timestamp"], value_vars=["Live Sentiment", "Model Drift"], var_name="Series", value_name="value")
            chart = (
                alt.Chart(melted)
                .mark_line(interpolate="monotone", point=True)
                .encode(
                    x=alt.X("timestamp:T", title="Pulse timestamp"),
                    y=alt.Y("value:Q", title="Scaled value"),
                    color=alt.Color("Series:N", title="Signal"),
                    tooltip=["timestamp:T", "Series:N", alt.Tooltip("value:Q", format=".3f")],
                )
                .properties(height=280)
            )
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("No live pulse captured yet — hit **Pulse now** to seed the stream.")

    # Evaluation
    with tab_eval:
        st.subheader("Final Recommendation (Models + News)")
        active_news_polarity = 0.0
        if st.session_state.get("news_result") and isinstance(st.session_state.news_result, dict):
            active_news_polarity = float(st.session_state.news_result.get("polarity", 0.0))
        elif st.session_state.get("live_pulse_latest"):
            active_news_polarity = float(st.session_state["live_pulse_latest"].get("avg_polarity", 0.0))
        fusion = fused_recommendation(active_news_polarity)
        st.markdown(f"**Decision:** {fusion['decision']} ({fusion['idea']}) — {fusion['confidence_label']}")
        with st.expander("Why this recommendation?"):
            st.write(f"- Model mean next-day price: {model_mean_next:.2f} vs today {today_close:.2f}")
            st.write(f"- Model signal: {model_signal:+.2f}, News signal: {fusion['news_signal']:+.0f}")
            st.write(f"- Weighted score (70% models / 30% news): {fusion['fused_score']:+.2f}")
        if active_news_polarity == 0.0:
            st.info("💡 Run a manual news analysis or start the Live News Pulse to blend sentiment into the recommendation.")
        st.markdown("---")
        st.subheader("Walk-forward evaluation (sliding windows)")
        st.caption("Compute average RMSE across multiple time windows for time-robust estimates.")
        if "wf_results" not in st.session_state or st.button("Run walk-forward evaluation (slow)"):
            lr_wf = walk_forward_average_rmse(df, lin_reg_predict, lookback_years=3.0, symbol=symbol)
            arima_wf = walk_forward_average_rmse(df, try_arima, lookback_years=2.0, symbol=symbol)
            lstm_wf = walk_forward_average_rmse(df, try_lstm, lookback_years=4.0, symbol=symbol)
            st.session_state.wf_results = {
                "Linear Regression": lr_wf,
                "ARIMA": arima_wf,
                "LSTM": lstm_wf
            }
        if "wf_results" in st.session_state:
            wf = st.session_state.wf_results
            st.table(pd.DataFrame.from_dict(wf, orient="index", columns=["Avg RMSE"]).round(3))

    # About
    with tab_about:
        st.subheader("About Tickerlytics")
        st.write("Tickerlytics blends price models (Linear Regression, ARIMA/SARIMAX, LSTM) with news sentiment to produce a fused recommendation and confidence.")


if __name__ == "__main__":
    main()
