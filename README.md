## Tickerlytics – Stock Market Prediction Web App

**Tickerlytics** is a Streamlit-based stock analysis and prediction app that combines:

- **Price models**: Linear Regression, ARIMA/SARIMAX and LSTM
- **Technical indicators**: RSI, MACD, EMAs, Bollinger Bands, volatility, volume signals, momentum/trend features
- **News sentiment**: Live and historical sentiment from Yahoo Finance RSS headlines

The app ingests historical prices from Yahoo Finance, builds a multi-model ensemble, blends it with news sentiment, and produces an intuitive **BUY / HOLD / SELL** style recommendation with confidence scoring.

---

## Features

- **Price history & snapshot**
  - Fetches up to the last 4 years of daily data for any Yahoo Finance ticker (e.g. `AAPL`, `TSLA`, `NIFTY.NS`)
  - Clean snapshot panel with latest OHLCV metrics

- **Multi-model forecasting**
  - **Linear Regression** with rich engineered features (technical indicators, momentum, trend, sentiment)
  - **ARIMA/SARIMAX** for classic time-series modelling
  - **LSTM** deep learning model for non‑linear patterns
  - Walk‑forward evaluation and RMSE/MAE metrics, with dynamic model weighting and outlier dropping

- **News sentiment & Live Pulse**
  - Pulls latest Yahoo Finance RSS headlines for the selected ticker
  - Uses TextBlob to compute sentiment polarity and counts of positive / negative / neutral headlines
  - **Live News Pulse** with auto-refresh and historical sentiment chart over time

- **Fused recommendation**
  - Blends model signal (price change expectation) with news sentiment into one fused score
  - Outputs **BUY / SELL / HOLD** decision, directional idea (RISE/FALL/SIDEWAYS) and confidence buckets

- **PDF export**
  - Generates a compact **PDF report** (via the Export button) with:
    - Model forecasts
    - Key metrics
    - News sentiment summary
    - Final recommendation

---

## Tech stack

- **Language**: Python 3.11+
- **Web framework**: Streamlit
- **Data**: `yfinance` (Yahoo Finance)
- **ML / Stats**: `scikit-learn`, `statsmodels`, `tensorflow`/`keras`, `numpy`, `pandas`
- **NLP**: `textblob`, `feedparser`
- **Visualization**: `altair`, Streamlit native charts
- **Reporting**: PDF generation (see implementation in `streamlit_app.py`)

All required dependencies are listed in `requirements.txt`.

---

## Getting started

### 1. Clone the repository

```bash
git clone <your-fork-or-repo-url>
cd Stock-Market-Prediction-Web-App-using-Machine-Learning-And-Sentiment-Analysis-master
```

### 2. Create and activate a virtual environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate          # macOS / Linux
# or on Windows:
# venv\Scripts\activate
```

> **Note**: On your machine you may already be using a `.venv311` environment; either is fine as long as Python ≥ 3.11 and the dependencies are installed.

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running the app

### Basic run

```bash
streamlit run streamlit_app.py
```

This will start Streamlit (by default on `http://localhost:8501`) and open your browser automatically.  
If your browser does not open, visit the printed URL manually.

### Custom host / port (example)

```bash
streamlit run streamlit_app.py --server.address=localhost --server.port=8507
```

You can also refer to **`RUN_GUIDE.md`** in this repo for a more detailed, developer‑oriented run guide (including background/nohup usage and port management).

---

## Usage overview

- **1. Select ticker and horizon**
  - Enter a valid Yahoo Finance ticker symbol in the main input.
  - Choose the forecast horizon (e.g. 7 days) and any model options exposed in the sidebar.

- **2. Run prediction**
  - Click **Predict** to fetch price history and run LR/ARIMA/LSTM models.
  - Explore the **Overview**, **Models**, **News**, **Evaluation**, and **About** tabs.

- **3. Analyze news sentiment**
  - In the **News** tab, choose number of headlines and click **Analyze News Sentiment**.
  - Optionally enable **Auto-refresh pulse** to track live sentiment over time.

- **4. Review final recommendation**
  - In the **Evaluation** tab, see the fused **BUY / SELL / HOLD** summary with explanations.

- **5. Export report**
  - After running predictions, click **Export Report** to generate and download a PDF summary.

---

## Troubleshooting

- **Port already in use**
  - Use a different port:
    ```bash
    streamlit run streamlit_app.py --server.port=8508
    ```

- **Virtual environment issues**
  - Ensure the environment is activated (you should see something like `(venv)` before your shell prompt).
  - Re‑install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

- **No data returned for a symbol**
  - Make sure the ticker is valid on Yahoo Finance (e.g. `AAPL`, `MSFT`, `RELIANCE.NS`).
  - Check that you have an active internet connection (the app relies on online APIs).

---

## Project structure (high level)

- **`streamlit_app.py`**: Main Streamlit application containing data fetching, feature engineering, models, sentiment, UI and export logic.
- **`requirements.txt`**: Python dependencies for the app.
- **`RUN_GUIDE.md`**: Detailed developer run guide (focused on macOS / local dev).
- **`Yahoo-Finance-Ticker-Symbols.csv`**: Helper CSV with sample Yahoo Finance ticker symbols.

---

## License and attribution

- The original project was inspired by a stock‑market prediction app that combined ML and sentiment analysis.  
- This Streamlit version (**Tickerlytics**) keeps the core idea but is implemented as a standalone, modern Streamlit dashboard.

See `LICENSE` for full licensing details (MIT).

