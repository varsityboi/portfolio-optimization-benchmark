"""Optimize the 25-stock p=1 QAOA angles with Bayesian optimization.

Uses the same exact noiseless objective and gamma scaling as the other optimizers. It
searches the same range as DE, without starting angles. After a few spread-out points,
a Gaussian process (Matern 5/2) models the objective, and each new point is the one
with the largest expected improvement. Everything is calculated locally: no circuit is
run and IBM is never contacted. Each run saves a new file in results/.
"""

import json
import time
from datetime import datetime

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm, qmc

import config as cfg
from portfolio_problem import load_problem
from qaoa_circuit import exact_p1_objective, ising_scale
from qubo_to_ising import qubo_to_ising

BOUNDS = [(0.0, 1.0), (-np.pi / 2, np.pi / 2)]   # [gamma_scaled, beta], same as DE
INITIAL_POINTS = 10
ITERATIONS = 60         # fixed budget: one objective evaluation each
SEED = 42
JITTER = 1e-8           # keeps the matrix calculations stable


def kernel(a, b, lengths):
    """Matern 5/2 correlation between two sets of points."""
    r = np.sqrt(5) * np.sqrt((((a[:, None] - b[None]) / lengths) ** 2).sum(axis=2))
    return (1 + r + r ** 2 / 3) * np.exp(-r)


def fit_length_scales(x, y):
    """Length scales with the highest likelihood (the signal variance is solved exactly)."""
    def negative_log_likelihood(log_lengths):
        k = kernel(x, x, np.exp(log_lengths)) + JITTER * np.eye(len(x))
        factor = cho_factor(k, lower=True)
        variance = y @ cho_solve(factor, y) / len(y)
        return 0.5 * len(y) * np.log(variance) + np.log(np.diag(factor[0])).sum()

    limits = [(np.log(0.02), np.log(3.0))] * 2
    fits = [minimize(negative_log_likelihood, np.log([length] * 2), method="L-BFGS-B",
                     bounds=limits) for length in (0.1, 0.5)]
    return np.exp(min(fits, key=lambda fit: fit.fun).x)


def next_point(x, y, rng):
    """The point in the unit square with the largest expected improvement."""
    y = (y - y.mean()) / y.std()
    lengths = fit_length_scales(x, y)
    factor = cho_factor(kernel(x, x, lengths) + JITTER * np.eye(len(x)), lower=True)
    weights = cho_solve(factor, y)
    variance = y @ weights / len(y)
    best = y.min()

    def expected_improvement(points):
        k = kernel(np.atleast_2d(points), x, lengths)
        spread = np.sqrt(np.maximum(
            variance * (1 - (k * cho_solve(factor, k.T).T).sum(axis=1)), 1e-18))
        gain = best - k @ weights
        return gain * norm.cdf(gain / spread) + spread * norm.pdf(gain / spread)

    nearby = x[y.argmin()] + rng.normal(0, 0.02, (1000, 2))
    candidates = np.clip(np.vstack([rng.random((2000, 2)), nearby]), 0, 1)
    return candidates[expected_improvement(candidates).argmax()]


def main():
    problem = load_problem(25)
    assert (problem.n, problem.k) == (25, 15)
    _, h, J = qubo_to_ising(problem.Q)
    scale = ising_scale(h, J)              # gamma = gamma_scaled / scale
    low, high = np.array(BOUNDS).T

    def objective(point):                  # point is in the unit square
        return exact_p1_objective(problem, low + point * (high - low))

    rng = np.random.default_rng(SEED)
    began = time.perf_counter()
    x = qmc.LatinHypercube(2, rng=rng).random(INITIAL_POINTS)
    values = np.array([objective(point) for point in x])
    for _ in range(ITERATIONS):
        # The model uses the logarithm, because the objective spans a wide range.
        point = next_point(x, np.log(values), rng)
        x = np.vstack([x, point])
        values = np.append(values, objective(point))
    seconds = time.perf_counter() - began

    best = int(values.argmin())
    gamma_scaled, beta = (float(value) for value in low + x[best] * (high - low))
    now = datetime.now()
    summary = {
        "finished_at": now.isoformat(timespec="seconds"),
        "optimizer": "Bayesian optimization",
        "num_stocks": problem.n, "num_selected": problem.k, "depth": 1,
        "gamma_scaled": gamma_scaled, "gamma": float(gamma_scaled / scale), "beta": beta,
        "final_expected_objective": float(values[best]),
        "function_evaluations": len(values), "iterations": ITERATIONS,
        "best_found_at_evaluation": best + 1, "optimization_seconds": seconds,
        "converged": None, "message": "Stopped at its fixed evaluation budget",
        "initial_points": INITIAL_POINTS, "seed": SEED,
        "gamma_scaled_bounds": BOUNDS[0], "beta_bounds": BOUNDS[1],
        "best_objective_so_far": np.minimum.accumulate(values).tolist(),
    }
    path = cfg.RESULTS_DIR / f"bayesian_25_stocks_{now:%Y%m%d_%H%M%S}.json"
    with open(path, "x", encoding="utf-8") as file:    # "x" never overwrites a file
        file.write(json.dumps(summary, indent=2) + "\n")

    print(f"Gamma (scaled):           {gamma_scaled}")
    print(f"Gamma (unscaled):         {summary['gamma']}")
    print(f"Beta:                     {beta}")
    print(f"Final expected objective: {summary['final_expected_objective']:.6f}")
    print(f"Function evaluations:     {len(values)} (best found at number {best + 1})")
    print(f"Iterations:               {ITERATIONS}")
    print(f"Optimization time:        {seconds:.2f} s")
    print("Converged:                not tested (stops at its fixed evaluation budget)")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
