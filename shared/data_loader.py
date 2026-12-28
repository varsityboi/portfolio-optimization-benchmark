import numpy as np
import yfinance as yf
from pathlib import Path

# 25 stocks for our experiments
TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    "NVDA", "TSLA", "JPM", "V", "MA",
    "WMT", "COST", "HD", "PG", "KO",
    "PEP", "NFLX", "AMD", "INTC", "ORCL",
    "CRM", "ADBE", "CSCO", "BAC", "DIS"
]

START_DATE = "2021-01-01"
END_DATE = "2026-01-01"


def download_stock_data():
    print("Downloading stock data...")

    data = yf.download(
        TICKERS,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        progress=True
    )

    # Extract adjusted closing prices
    prices = data["Close"]

    # Remove dates where any stock has missing data
    prices = prices.dropna()

    # Save prices
    output_path = Path(__file__).parent / "stock_prices.csv"
    prices.to_csv(output_path)

    print("\nDownload complete!")
    print("Price data shape:", prices.shape)
    print("Saved to:", output_path)

    return prices


if __name__ == "__main__":
    prices = download_stock_data()
    print("\nFirst five rows:")
    print(prices.head())
    # Calculate daily returns
    returns = prices.pct_change().dropna()

    # Calculate expected daily returns
    expected_returns = returns.mean()

    # Calculate daily covariance matrix
    covariance_matrix = returns.cov()

    # Annualize
    annual_returns = expected_returns * 252
    annual_covariance = covariance_matrix * 252

    print("\nAnnual expected returns:")
    print(annual_returns)

    print("\nAnnual covariance matrix:")
    print(annual_covariance)

    print("\nCovariance matrix shape:", annual_covariance.shape)
    # QUBO formulation

    lambda_value = 1
    num_stocks = 25
    stocks_to_select = 15

    # Convert data into NumPy arrays
    mu = annual_returns.to_numpy()
    sigma = annual_covariance.to_numpy()

    # Financial objective matrix
    Q_base = lambda_value * sigma - np.diag(mu)

    # Calculate B
    B = (
        np.sum(np.abs(np.diag(Q_base)))
        + 2 * np.sum(np.abs(np.triu(Q_base, k=1)))
    )

    # Calculate penalty coefficient
    P = 2 * B + 1

    print("\nQUBO parameters:")
    print("Lambda:", lambda_value)
    print("B:", B)
    print("Penalty P:", P)

    # Construct the penalty matrix
    Q_penalty = P * (
        np.ones((num_stocks, num_stocks))
        - 2 * stocks_to_select * np.eye(num_stocks)
    )

    # Construct the final QUBO matrix
    Q = Q_base + Q_penalty

    print("\nFinal QUBO matrix shape:", Q.shape)
    print("\nFinal QUBO matrix:")
    print(Q)
    # Test QUBO constraint penalty

    x_valid = np.zeros(num_stocks)
    x_valid[:15] = 1

    x_invalid = np.zeros(num_stocks)
    x_invalid[:14] = 1

    valid_count = int(np.sum(x_valid))
    invalid_count = int(np.sum(x_invalid))

    valid_penalty = P * (valid_count - stocks_to_select) ** 2
    invalid_penalty = P * (invalid_count - stocks_to_select) ** 2

    print("\nConstraint validation:")
    print("Valid portfolio selected:", valid_count)
    print("Valid portfolio penalty:", valid_penalty)

    print("\nInvalid portfolio selected:", invalid_count)
    print("Invalid portfolio penalty:", invalid_penalty)

    # Calculate energy using the final QUBO matrix
    energy_from_Q = x_valid.T @ Q @ x_valid + P * stocks_to_select ** 2

    # Calculate energy using the original objective
    risk = x_valid.T @ sigma @ x_valid
    expected_return = mu.T @ x_valid

    energy_original = (
        lambda_value * risk
        - expected_return
        + P * (np.sum(x_valid) - stocks_to_select) ** 2
    )

    print("\nEnergy validation:")
    print("Energy from Q matrix:", energy_from_Q)
    print("Original objective:", energy_original)

    print("Difference:", energy_original - energy_from_Q)

    # Save the QUBO matrix used by every solver
    np.save(Path(__file__).parent / "Q.npy", Q)
