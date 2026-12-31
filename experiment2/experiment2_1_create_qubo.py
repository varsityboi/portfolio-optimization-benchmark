"""Experiment 2, step 1: download 30 new stocks and build the QUBO (select 18).

Same dates, formulas and penalty as Experiment 1 (shared/data_loader.py). None of these
stocks is in Experiment 1. If the prices were already downloaded they are used again, so
that every method always solves exactly the same problem.
"""

import numpy as np
import pandas as pd

from experiment2_common import NUM_STOCKS, PRICES_PATH, QUBO_PATH, STOCKS_TO_SELECT

TICKERS = [
    "UNH", "JNJ", "LLY", "PFE", "MRK", "ABBV", "TMO", "ABT",    # health care
    "XOM", "CVX", "COP", "NEE",                                 # energy and utilities
    "CAT", "HON", "BA", "GE", "UPS", "LMT",                     # industrials
    "MCD", "NKE", "SBUX", "LOW", "TGT",                         # consumer
    "GS", "MS", "WFC", "AXP",                                   # finance
    "QCOM", "TXN", "IBM",                                       # technology
]
START_DATE, END_DATE = "2021-01-01", "2026-01-01"
RISK_LAMBDA = 1.0


def load_prices():
    if PRICES_PATH.exists():
        print("Using the saved prices:", PRICES_PATH)
        return pd.read_csv(PRICES_PATH, index_col=0)
    import yfinance as yf
    print("Downloading stock data...")
    prices = yf.download(TICKERS, start=START_DATE, end=END_DATE, auto_adjust=True)["Close"]
    missing = [ticker for ticker in TICKERS
               if ticker not in prices or prices[ticker].isna().mean() > 0.01]
    if missing:
        raise SystemExit(f"Prices are missing for {', '.join(missing)}. Nothing was saved.")
    prices = prices.dropna()
    prices.to_csv(PRICES_PATH)
    return pd.read_csv(PRICES_PATH, index_col=0)     # exactly what later runs will read


def main():
    prices = load_prices()
    n, k = prices.shape[1], STOCKS_TO_SELECT
    if n != NUM_STOCKS or set(prices.columns) != set(TICKERS):
        raise SystemExit("The saved prices do not contain exactly these 30 stocks")
    returns = prices.pct_change().dropna()
    mu = returns.mean().to_numpy() * 252             # yearly expected returns
    sigma = returns.cov().to_numpy() * 252           # yearly covariance (risk)

    # Minimize risk - return + P * (number selected - 18)**2
    base = RISK_LAMBDA * sigma - np.diag(mu)
    bound = np.abs(np.diag(base)).sum() + 2 * np.abs(np.triu(base, 1)).sum()
    penalty = 2 * bound + 1
    Q = base + penalty * (np.ones((n, n)) - 2 * k * np.eye(n))

    # Check: Q plus its constant must equal the original formula for any portfolio
    for x in np.random.default_rng(42).integers(0, 2, (1000, n)):
        original = RISK_LAMBDA * x @ sigma @ x - mu @ x + penalty * (x.sum() - k) ** 2
        assert abs(x @ Q @ x + penalty * k ** 2 - original) < 1e-6

    np.savez(QUBO_PATH, Q=Q, k=k, penalty=penalty, tickers=np.array(prices.columns, dtype=str))
    print(f"\nPrices:     {len(prices)} days, {prices.index[0]} to {prices.index[-1]}")
    print(f"Stocks:     {' '.join(prices.columns)}")
    print(f"QUBO:       {Q.shape[0]} x {Q.shape[1]}, select {k}, penalty P = {penalty:.4f}")
    print(f"Constant:   {penalty * k ** 2:.4f} (objective = energy + this constant)")
    print("Checked:    QUBO matches the original formula for 1,000 random portfolios")
    print("Saved:     ", QUBO_PATH)


if __name__ == "__main__":
    main()
