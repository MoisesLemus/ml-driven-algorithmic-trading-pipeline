# ML-Driven Algorithmic Trading Pipeline

An end-to-end quantitative trading system that applies machine learning to filter technical analysis signals in cryptocurrency markets.

## Overview

This project builds a complete trading pipeline using historical SOL/USD data. A baseline RSI strategy is enhanced using a Random Forest classifier to improve trade selection and reduce drawdowns.

The goal is not to predict the market directly, but to filter low-quality trades and improve overall system performance.

## Features

- Data processing and resampling (1-min → 15-min candles)
- Technical indicators:
  - RSI
  - EMA (200)
  - Volatility, momentum, trend features
- Custom feature engineering (z-scores, momentum shifts, etc.)
- Label generation based on forward price movement
- Walk-forward validation (prevents lookahead bias)
- Random Forest classification model
- ML-based trade filtering
- Realistic backtesting engine:
  - Transaction fees
  - Position sizing
  - Stop-loss / take-profit logic

## Strategy Logic

### Base Strategy

- Entry: RSI < 45
- Exit:
  - Take profit: +1%
  - Stop loss: -0.5%

### ML Filter

- Model: Random Forest Classifier
- Inputs: engineered technical features
- Output: probability of trade success
- Trades are only taken if: ml_score > threshold (top ~15%)

## Results (Sample Backtest)

Metric              | Base Strategy | ML Filtered
--------------------|--------------|-------------
Final Balance       | $711         | $1018
Profit Factor       | 0.66         | 1.23
Max Drawdown        | 32.6%        | 4.7%
Sharpe Ratio        | -1.69        | 0.30
Win Rate            | 6.5%         | 31.2%
Trades              | 253          | 23

## Key Insight

The base RSI strategy is unprofitable.
The ML model does not predict the market — it filters out bad trades, significantly improving risk-adjusted performance.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn (Random Forest)
- Time-series data processing

## How to Run

1. Clone the repository:
git clone https://github.com/MoisesLemus/ml-trading-pipeline.git
cd ml-trading-pipeline

2. Install dependencies:
pip install pandas numpy scikit-learn

3. Add your dataset:
Place SOL_USD_1min.csv in the project directory

4. Run the script:
python3 ml_filter.py

## Notes

- This is a research/backtesting project and not financial advice
- Results are sensitive to parameter choices and market conditions

## Future Improvements

- Improve signal generation logic
- Optimize feature selection
- Tune model hyperparameters
- Integrate live trading execution

## Author

Moises Lemus
https://github.com/MoisesLemus
