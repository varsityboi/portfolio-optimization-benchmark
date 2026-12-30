"""Optimize the 25-stock p=1 QAOA angles with Powell's method.

Uses the same exact noiseless objective, starting angles and gamma scaling as the
COBYLA optimization in stage2.py. Everything is calculated locally: no circuit is
run and IBM is never contacted. Each run saves a new file in results/.
"""

import json
import time
from datetime import datetime

import numpy as np
from scipy.optimize import minimize

import config as cfg
from portfolio_problem import load_problem
from qaoa_circuit import exact_p1_objective, ising_scale, noiseless_warm_start
from qubo_to_ising import qubo_to_ising

TOLERANCE = 1e-5       # same as COBYLA in stage2.py
INITIAL_STEP = 0.01    # same as COBYLA's rhobeg in stage2.py
MAX_ITERATIONS = 100   # Powell iterations; each one uses many objective evaluations


def main():
    problem = load_problem(25)
    assert (problem.n, problem.k) == (25, 15)
    _, h, J = qubo_to_ising(problem.Q)
    scale = ising_scale(h, J)              # gamma = gamma_scaled / scale

    def objective(theta):                  # theta = [gamma_scaled, beta]
        return exact_p1_objective(problem, theta)

    start = noiseless_warm_start(problem)
    initial = objective(start)

    # No bounds, as in stage2.py. Powell's default first step is 1.0, which could jump
    # away from the starting angles, so it is set to COBYLA's first step instead.
    began = time.perf_counter()
    result = minimize(objective, start, method="Powell", tol=TOLERANCE,
                      options={"direc": INITIAL_STEP * np.eye(2), "maxiter": MAX_ITERATIONS})
    seconds = time.perf_counter() - began
    gamma_scaled, beta = (float(value) for value in result.x)

    now = datetime.now()
    summary = {
        "finished_at": now.isoformat(timespec="seconds"),
        "optimizer": "Powell", "num_stocks": problem.n, "num_selected": problem.k, "depth": 1,
        "initial_gamma_scaled": float(start[0]), "initial_beta": float(start[1]),
        "gamma_scaled": gamma_scaled, "gamma": float(gamma_scaled / scale), "beta": beta,
        "initial_objective": float(initial),
        "final_expected_objective": float(objective(result.x)),
        "function_evaluations": int(result.nfev), "iterations": int(result.nit),
        "optimization_seconds": seconds,
        "converged": bool(result.success), "status": int(result.status),
        "message": str(result.message),
        "tolerance": TOLERANCE, "initial_step": INITIAL_STEP, "max_iterations": MAX_ITERATIONS,
    }
    path = cfg.RESULTS_DIR / f"powell_25_stocks_{now:%Y%m%d_%H%M%S}.json"
    with open(path, "x", encoding="utf-8") as file:    # "x" never overwrites a file
        file.write(json.dumps(summary, indent=2) + "\n")

    print(f"Gamma (scaled):           {gamma_scaled}")
    print(f"Gamma (unscaled):         {summary['gamma']}")
    print(f"Beta:                     {beta}")
    print(f"Initial objective:        {summary['initial_objective']:.6f}")
    print(f"Final expected objective: {summary['final_expected_objective']:.6f}")
    print(f"Function evaluations:     {summary['function_evaluations']}")
    print(f"Iterations:               {summary['iterations']}")
    print(f"Optimization time:        {seconds:.2f} s")
    print(f"Converged:                {summary['converged']} ({summary['message']})")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
