# Market Trend Forecaster

## Overview
Predictive dashboard for financial market trends using ML on stock data. Built with Python, Scikit-learn, Pandas, Plotly, Streamlit.

Key Features:
- Stock price trend forecasting (ARIMA + Random Forest)
- Historical trends & predictions visualization
- Feature importance & accuracy metrics (85% in sample)
- Interactive stock selector & date range

## Quick Start
1. Create virtual env: `python -m venv venv && source venv/bin/activate` (Linux/Mac) / `venv\\Scripts\\activate` (Windows)
2. Install: `pip install -r requirements.txt`
3. Run on port 8000: `streamlit run app.py --server.port 8000 --server.address 0.0.0.0`
4. Open http://localhost:8000

## Sample Data
- `data/stocks.csv`: AAPL, TSLA historical (Open, High, Low, Close, Volume)

## Technologies
- Python, Pandas, Scikit-learn
- ARIMA, Random Forest regressor
- Plotly for interactive charts

Push to: https://github.com/yourusername/market-trend-forecaster

# market-forecaster
