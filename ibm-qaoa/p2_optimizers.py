"""Optimize the 25-stock QAOA angles for p=2 (two layers) with five methods.

COBYLA, Powell and L-BFGS-B start from the same angles. DE and Bayesian optimization
search the whole range without starting angles. All of them minimize the same exact,
noiseless expected objective as at p=1. Everything is calculated locally: IBM is never
contacted. Each method saves a new file in results/. The p=1 files are not used or changed,
except that the starting angles are derived from the p=1 warm start.

    python ibm-qaoa/p2_optimizers.py                  all five
    python ibm-qaoa/p2_optimizers.py powell de        only these
"""

import argparse
import json
import time
from datetime import datetime

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import differential_evolution, minimize
from scipy.stats import norm, qmc

import config as cfg
from bayesian_optimizer import JITTER, kernel
from fast_simulator import FastSimulator
from portfolio_problem import load_problem
from qaoa_circuit import noiseless_warm_start

# Angles are always ordered [gamma_1, gamma_2, beta_1, beta_2], with gammas scaled.
BOUNDS = [(0.0, 1.0)] * 2 + [(-np.pi / 2, np.pi / 2)] * 2    # same ranges as p=1
LOW, HIGH = np.array(BOUNDS).T
SEED = 42
TOLERANCE = 1e-5
FIRST_STEP = 0.01                   # COBYLA and Powell, same as p=1
GRADIENT_STEP = 1e-3                # large enough for the single-precision simulator
DE_SETTINGS = {"popsize": 10, "maxiter": 40, "tol": 1e-5, "polish": False}
BAYESIAN_START, BAYESIAN_ITERATIONS = 20, 130


def starting_angles(problem):
    """gamma grows and beta shrinks over the layers, based on the p=1 warm start."""
    gamma, beta = noiseless_warm_start(problem)
    return np.array([gamma / 2, gamma, beta, beta / 2])


def cobyla(objective, start):
    return minimize(objective, start, method="COBYLA", tol=TOLERANCE,
                    options={"rhobeg": FIRST_STEP, "maxiter": 400})


def powell(objective, start):
    return minimize(objective, start, method="Powell", tol=TOLERANCE,
                    options={"direc": FIRST_STEP * np.eye(4), "maxiter": 100, "maxfev": 600})


def lbfgsb(objective, start):
    def gradient(theta):            # central differences
        steps = GRADIENT_STEP * np.eye(4)
        return np.array([(objective(theta + s) - objective(theta - s)) / (2 * GRADIENT_STEP)
                         for s in steps])

    return minimize(objective, start, jac=gradient, method="L-BFGS-B", bounds=BOUNDS,
                    tol=TOLERANCE, options={"maxiter": 100})


def de(objective, start):
    return differential_evolution(objective, BOUNDS, rng=SEED, **DE_SETTINGS)


def next_point(x, y, rng):
    """Largest expected improvement, as in bayesian_optimizer.py but for four angles."""
    y = (y - y.mean()) / y.std()

    def negative_log_likelihood(log_lengths):
        k = kernel(x, x, np.exp(log_lengths)) + JITTER * np.eye(len(x))
        factor = cho_factor(k, lower=True)
        variance = y @ cho_solve(factor, y) / len(y)
        return 0.5 * len(y) * np.log(variance) + np.log(np.diag(factor[0])).sum()

    fits = [minimize(negative_log_likelihood, np.log([length] * 4), method="L-BFGS-B",
                     bounds=[(np.log(0.02), np.log(3.0))] * 4) for length in (0.1, 0.5)]
    lengths = np.exp(min(fits, key=lambda fit: fit.fun).x)
    factor = cho_factor(kernel(x, x, lengths) + JITTER * np.eye(len(x)), lower=True)
    weights = cho_solve(factor, y)
    variance = y @ weights / len(y)

    best = x[y.argmin()]
    candidates = np.clip(np.vstack([rng.random((4000, 4)),
                                    best + rng.normal(0, 0.05, (1500, 4)),
                                    best + rng.normal(0, 0.01, (1500, 4))]), 0, 1)
    k = kernel(candidates, x, lengths)
    spread = np.sqrt(np.maximum(
        variance * (1 - (k * cho_solve(factor, k.T).T).sum(axis=1)), 1e-18))
    gain = y.min() - k @ weights
    improvement = gain * norm.cdf(gain / spread) + spread * norm.pdf(gain / spread)
    return candidates[improvement.argmax()]


def bayesian(objective, start):
    rng = np.random.default_rng(SEED)
    x = qmc.LatinHypercube(4, rng=rng).random(BAYESIAN_START)      # in the unit cube
    values = np.array([objective(LOW + point * (HIGH - LOW)) for point in x])
    for _ in range(BAYESIAN_ITERATIONS):
        point = next_point(x, np.log(values), rng)
        x = np.vstack([x, point])
        values = np.append(values, objective(LOW + point * (HIGH - LOW)))
    return None                     # main() keeps the best angles that were evaluated


# name: (function, uses the starting angles)
METHODS = {"cobyla": ("COBYLA", cobyla, True), "powell": ("Powell", powell, True),
           "lbfgsb": ("L-BFGS-B", lbfgsb, True), "de": ("DE", de, False),
           "bayesian": ("Bayesian", bayesian, False)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("methods", nargs="*", metavar="method",
                        help=f"any of: {', '.join(METHODS)} (default: all)")
    chosen = parser.parse_args().methods or list(METHODS)
    if unknown := set(chosen) - set(METHODS):
        parser.error(f"unknown method: {', '.join(sorted(unknown))}")

    problem = load_problem(25)
    assert (problem.n, problem.k) == (25, 15)
    simulator = FastSimulator(problem)
    start = starting_angles(problem)
    initial = simulator.expected_objective(start)
    print(f"Starting angles {np.round(start, 6)}: expected objective {initial:.4f}", flush=True)

    for key in chosen:
        name, method, uses_start = METHODS[key]
        history = []

        def objective(theta):
            value = simulator.expected_objective(theta)
            history.append((value, *map(float, theta)))
            if len(history) % 25 == 0:
                print(f"  {name}: {len(history)} evaluations, best {min(history)[0]:.4f}",
                      flush=True)
            return value

        print(f"\n{name}", flush=True)
        began = time.perf_counter()
        result = method(objective, start)
        seconds = time.perf_counter() - began
        best, *theta = min(history)          # the best angles this method evaluated

        now = datetime.now()
        summary = {
            "finished_at": now.isoformat(timespec="seconds"), "optimizer": name,
            "num_stocks": problem.n, "num_selected": problem.k, "depth": 2,
            "gammas_scaled": theta[:2], "gammas": [g / simulator.scale for g in theta[:2]],
            "betas": theta[2:], "final_expected_objective": best,
            "starting_angles": start.tolist() if uses_start else None,
            "initial_objective": initial if uses_start else None,
            "function_evaluations": len(history),
            "iterations": BAYESIAN_ITERATIONS if result is None else
            (int(result.nit) if "nit" in result else None),
            "optimization_seconds": seconds,
            "converged": None if result is None else bool(result.success),
            "message": "Stopped at its fixed evaluation budget" if result is None
            else str(result.message),
            "seed": None if uses_start else SEED,
            "best_objective_so_far": np.minimum.accumulate([h[0] for h in history]).tolist(),
        }
        path = cfg.RESULTS_DIR / f"p2_{key}_25_stocks_{now:%Y%m%d_%H%M%S}.json"
        with open(path, "x", encoding="utf-8") as file:    # "x" never overwrites a file
            file.write(json.dumps(summary, indent=2) + "\n")
        print(f"  Gammas (scaled):          {theta[0]:.6f}, {theta[1]:.6f}")
        print(f"  Betas:                    {theta[2]:.6f}, {theta[3]:.6f}")
        print(f"  Final expected objective: {best:.4f}")
        print(f"  Evaluations and time:     {len(history)}, {seconds:.1f} s")
        print(f"  Converged:                {summary['converged']} ({summary['message']})")
        print(f"  Saved: {path}", flush=True)


if __name__ == "__main__":
    main()
