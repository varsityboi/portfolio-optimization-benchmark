"""The portfolio QUBO, its penalty constant, and exact reference values.

Energies: x.T @ Q @ x omits the constant P * k**2. Adding it back gives

    E(x) = lambda * x.T @ Sigma @ x - mu.T @ x + P * (sum(x) - k)**2

which this code calls the "objective". Both have the same best portfolio.
"""

from dataclasses import dataclass
from math import comb

import numpy as np
import pandas as pd

import config as cfg


@dataclass
class PortfolioProblem:
    Q: np.ndarray
    k: int
    penalty: float
    tickers: list

    @property
    def n(self):
        return self.Q.shape[0]

    @property
    def offset(self):
        """The constant P * k**2 that Q cannot store."""
        return self.penalty * self.k ** 2

    def qubo_energy(self, x):
        x = np.asarray(x, dtype=float)
        return np.einsum("...i,ij,...j->...", x, self.Q, x)

    def objective(self, x):
        return self.qubo_energy(x) + self.offset


def _returns_and_covariance():
    """Same calculation as shared/data_loader.py, from the saved prices."""
    prices = pd.read_csv(cfg.PRICES_PATH, index_col=0)
    returns = prices.pct_change().dropna()
    return (returns.mean().to_numpy() * 252, returns.cov().to_numpy() * 252,
            list(prices.columns))


def load_problem(num_stocks=cfg.FULL_NUM_STOCKS):
    """Load the real problem, or a sub-portfolio of its first num_stocks stocks.

    A sub-portfolio keeps the real returns and covariances, selects 60% of the
    stocks (as 15 of 25 does) and applies data_loader.py's penalty formula.
    """
    Q = np.load(cfg.Q_PATH)
    k = cfg.FULL_STOCKS_TO_SELECT
    mu, sigma, tickers = _returns_and_covariance()

    # Recover P from Q, which also proves that Q matches the saved prices.
    remainder = Q - (cfg.RISK_LAMBDA * sigma - np.diag(mu))
    penalty = float(remainder[0, 1])
    n = len(Q)
    expected = penalty * (np.ones((n, n)) - 2 * k * np.eye(n))
    if not np.allclose(remainder, expected, atol=1e-8):
        raise ValueError("Q.npy does not match stock_prices.csv: regenerate both together")

    if num_stocks == n:
        return PortfolioProblem(Q, k, penalty, tickers)

    m = num_stocks
    k = round(0.6 * m)
    base = cfg.RISK_LAMBDA * sigma[:m, :m] - np.diag(mu[:m])
    bound = np.abs(np.diag(base)).sum() + 2 * np.abs(np.triu(base, 1)).sum()
    penalty = 2 * bound + 1
    sub_q = base + penalty * (np.ones((m, m)) - 2 * k * np.eye(m))
    return PortfolioProblem(sub_q, k, penalty, tickers[:m])


def all_objectives(problem):
    """Objective of all 2**n portfolios. Bit i of the array index is x_i."""
    n, Q = problem.n, problem.Q
    low = n // 2
    a = ((np.arange(1 << low)[:, None] >> np.arange(low)) & 1).astype(float)
    b = ((np.arange(1 << (n - low))[:, None] >> np.arange(n - low)) & 1).astype(float)
    e_low = np.einsum("ij,jk,ik->i", a, Q[:low, :low], a)
    e_high = np.einsum("ij,jk,ik->i", b, Q[low:, low:], b) + problem.offset
    cross = 2 * a @ Q[:low, low:]
    out = np.empty((len(b), len(a)), dtype=np.float32)
    for row in range(len(b)):
        out[row] = e_high[row] + e_low + cross @ b[row]
    return out.ravel()


def selected_counts(n):
    """Number of selected stocks for all 2**n portfolios."""
    counts = np.zeros(1, dtype=np.uint8)
    for _ in range(n):
        counts = np.concatenate([counts, counts + 1])
    return counts


def index_to_x(index, n):
    return (int(index) >> np.arange(n)) & 1


@dataclass
class Reference:
    """Exact values found by enumerating every portfolio."""
    best_x: np.ndarray
    best: float
    worst_feasible: float
    uniform_mean: float
    uniform_feasible_probability: float
    feasible_sorted: np.ndarray

    def random_best(self, shots):
        """Median best feasible objective from `shots` uniformly random bitstrings."""
        # P(no sample among the best r feasible states) = (1 - r / 2**n) ** shots
        total = len(self.feasible_sorted) / self.uniform_feasible_probability
        rank = int(np.ceil(total * (1 - 0.5 ** (1 / shots))))
        if rank > len(self.feasible_sorted):
            return float("nan")
        return float(self.feasible_sorted[rank - 1])


def exact_reference(problem, objectives=None):
    if objectives is None:
        objectives = all_objectives(problem)
    feasible = np.flatnonzero(selected_counts(problem.n) == problem.k)
    values = objectives[feasible]
    best_x = index_to_x(feasible[values.argmin()], problem.n)
    return Reference(
        best_x=best_x,
        best=float(problem.objective(best_x)),
        worst_feasible=float(values.max()),
        uniform_mean=float(objectives.mean(dtype=np.float64)),
        uniform_feasible_probability=comb(problem.n, problem.k) / 2 ** problem.n,
        feasible_sorted=np.sort(values),
    )
