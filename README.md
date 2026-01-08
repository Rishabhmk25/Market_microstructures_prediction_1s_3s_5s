# Market Microstructures Prediction (1s, 3s, 5s)

## 📌 Project Overview
This project focuses on **High-Frequency Trading (HFT)** signals for Bitcoin (BTCUSDT). It leverages machine learning (LightGBM) to predict short-term price movements over 1-second, 3-second, and 5-second horizons.

The core objective is to identify **microstructure alpha** hidden in trade flow data—specifically looking at Order Flow Imbalance (OFI), volume entropy, and trade interactions—to build a "Sniper" strategy that only executes when prediction confidence is high (>60%).

## 📂 Dataset
The project utilizes high-resolution tick data from Binance:
*   **Source:** Binance Public Data
*   **Asset:** BTCUSDT
*   **Date:** 2025-12-18
*   **Files:** Both of the below given files are downloaded from https://data.binance.vision/?prefix=data/spot/daily/
    *   `BTCUSDT-trades-2025-12-18.csv`: Tick-level trade data (Price, Qty, Timestamp, Maker/Taker).
    *   `BTCUSDT-1s-2025-12-18.csv`: 1-second OHLCV klines (used for validation).

## ⚙️ Technical Approach

### 1. Data Cleaning & Microstructure pipelines (`data_cleaning.ipynb`)
Raw trade data is noisy and unstructured. We processed it into a 1-second aggregated timeframe:
*   **Timestamp Normalization:** Corrected microsecond/millisecond discrepancies to ensure monotonic time indexing.
*   **Trade Classification:** Tagged every trade as "Buyer-Initiated" or "Seller-Initiated" to calculate **Signed Volume**.
*   **Feature Engineering:**
    *   **OFI (Order Flow Imbalance):** The net pressure of buy vs. sell volume per second.
    *   **Volume Entropy:** A measure of whether volume is coming from many small traders (high entropy) or few large whales (low entropy).
    *   **Volatility:** Standard deviation of price within the 1s window.
*   **Target Generation:** We defined a **3-Class Target (Up / Flat / Down)** based on future log-returns. The "Flat" threshold is dynamic, scaled by current volatility (0.5 * sigma), adapting to market conditions.

### 2. Machine Learning Model (`train_model.ipynb`)
*   **Algorithm:** LightGBM Classifier.
*   **Objective:** Multi-class classification (3 classes).
*   **Validation:** Strict **Time-Series Split** (First 80% Train, Last 20% Test). Shuffling was explicitly disabled to prevent data leakage.
*   **Handling Imbalance:** Used `class_weight='balanced'` because market prices are "Flat" (noise) most of the time.

### 3. The "Sniper" Strategy (`sniper_strategy.ipynb`)
Instead of trading every signal, we filter for quality:
*   **Confidence Threshold:** The model must predict a probability > **60%** for a directional move.
*   **Execution:** Simulates entry at mid-price (VWAP) and accounts for a 0.1% taker fee (though this was found to be a major hurdle in backtesting).

---

## 🛑 Challenges & "Problems Faced"
*(Issues encountered and resolved prior to the final Sniper Strategy implementation)*

### 1. The "VWAP Divergence" Leakage Trap
In earlier iterations, we engineered a feature called `vwap_divergence` (Price - VWAP).
*   **Problem:** The calculation inadvertently included data from the *current* second's close, effectively peeking at the outcome we were trying to predict. The model achieved unrealistic accuracy (99%).
*   **Fix:** Identified via feature importance analysis and explicitly dropped this column from the feature set in `train_model.ipynb`.

### 2. The Non-Stationarity Pitfall
We initially trained on raw prices (`close`, `high`, `low`).
*   **Problem:** Tree-based models (like LightGBM) cannot extrapolate prices they haven't seen before. If BTC moved from 95k to 96k, the model failed.
*   **Fix:** Dropped all raw price columns. The model now only sees **stationary derivatives** (returns, imbalances, ratios, and volatility) which generalize across different price levels.

### 3. The "Flat Market" Bias
*   **Problem:** In HFT, prices don't change every second. The dataset was 90% "Flat" (0 movement). The model learned to simply predict "Flat" all the time to maximize accuracy, resulting in zero trades.
*   **Fix:**
    *   Implemented `class_weight='balanced'` to force the model to care about Up/Down moves.
    *   Adjusted the target threshold using volatility scaling (`0.5 * sigma`) to make the "Flat" bucket smaller during active periods.

### 4. Mid-Price Definition
*   **Problem:** Using `close` price at 1s intervals was noisy. A single small trade at the last millisecond could distort the labelled return.
*   **Fix:** Switched to **1s VWAP (Volume Weighted Average Price)** as the "Mid-Price". This smoothens out noise and represents the true "fair value" of that second.
