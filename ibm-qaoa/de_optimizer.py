"""Optimize the 25-stock p=1 QAOA angles with Differential Evolution (DE).

Uses the same exact noiseless objective and gamma scaling as COBYLA (stage2.py) and
Powell. DE searches the whole range below instead of starting from given angles.
Everything is calculated locally: no circuit is run and IBM is never contacted.
Each run saves a new file in results/.
"""

import json
import time
from datetime import datetime

import numpy as np
from scipy.optimize import differential_evolution

import config as cfg
from portfolio_problem import load_problem
from qaoa_circuit import exact_p1_objective, ising_scale
from qubo_to_ising import qubo_to_ising

# The range that noiseless_warm_start searches; beta covers one full period.
BOUNDS = [(0.0, 1.0), (-np.pi / 2, np.pi / 2)]   # [gamma_scaled, beta]
SETTINGS = {"popsize": 15, "maxiter": 200, "tol": 1e-5, "polish": False}
SEED = 42


def main():
    problem = load_problem(25)
    assert (problem.n, problem.k) == (25, 15)
    _, h, J = qubo_to_ising(problem.Q)
    scale = ising_scale(h, J)              # gamma = gamma_scaled / scale

    def objective(theta):                  # theta = [gamma_scaled, beta]
        return exact_p1_objective(problem, theta)

    # polish=False keeps this pure DE, without a final gradient-based search.
    began = time.perf_counter()
    result = differential_evolution(objective, BOUNDS, rng=SEED, **SETTINGS)
    seconds = time.perf_counter() - began
    gamma_scaled, beta = (float(value) for value in result.x)

    now = datetime.now()
    summary = {
        "finished_at": now.isoformat(timespec="seconds"),
        "optimizer": "Differential Evolution",
        "num_stocks": problem.n, "num_selected": problem.k, "depth": 1,
        "gamma_scaled": gamma_scaled, "gamma": float(gamma_scaled / scale), "beta": beta,
        "final_expected_objective": float(objective(result.x)),
        "function_evaluations": int(result.nfev), "iterations": int(result.nit),
        "optimization_seconds": seconds,
        "converged": bool(result.success), "message": str(result.message),
        "gamma_scaled_bounds": BOUNDS[0], "beta_bounds": BOUNDS[1], "seed": SEED, **SETTINGS,
    }
    path = cfg.RESULTS_DIR / f"de_25_stocks_{now:%Y%m%d_%H%M%S}.json"
    with open(path, "x", encoding="utf-8") as file:    # "x" never overwrites a file
        file.write(json.dumps(summary, indent=2) + "\n")

    print(f"Gamma (scaled):           {gamma_scaled}")
    print(f"Gamma (unscaled):         {summary['gamma']}")
    print(f"Beta:                     {beta}")
    print(f"Final expected objective: {summary['final_expected_objective']:.6f}")
    print(f"Function evaluations:     {summary['function_evaluations']}")
    print(f"Iterations (generations): {summary['iterations']}")
    print(f"Optimization time:        {seconds:.2f} s")
    print(f"Converged:                {summary['converged']} ({summary['message']})")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
