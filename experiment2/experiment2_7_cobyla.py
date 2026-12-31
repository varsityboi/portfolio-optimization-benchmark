"""Experiment 2, step 7: tune gamma and beta for p=1 QAOA with COBYLA.

Same exact noiseless objective, starting-point search and settings as Experiment 1
(stage2.py). Calculated locally: no circuit is run and IBM is never contacted.
"""

import time

from scipy.optimize import minimize

from experiment2_common import load_problem, save_result
from qaoa_circuit import exact_p1_objective, ising_scale, noiseless_warm_start
from qubo_to_ising import qubo_to_ising

SETTINGS = {"tol": 1e-5, "options": {"rhobeg": 0.01, "maxiter": 100}}


def main():
    problem = load_problem()
    _, h, J = qubo_to_ising(problem.Q)
    scale = ising_scale(h, J)                    # gamma = gamma_scaled / scale

    began = time.perf_counter()
    start = noiseless_warm_start(problem)        # grid search for the starting angles
    grid_seconds = time.perf_counter() - began
    began = time.perf_counter()
    result = minimize(lambda theta: exact_p1_objective(problem, theta), start,
                      method="COBYLA", **SETTINGS)
    seconds = time.perf_counter() - began
    gamma_scaled, beta = map(float, result.x)

    print("COBYLA, EXPERIMENT 2 (p=1)")
    print(f"Starting angles:        gamma {start[0]:.6f} (scaled), beta {start[1]:.6f}")
    print(f"Gamma (scaled):         {gamma_scaled}")
    print(f"Gamma (unscaled):       {gamma_scaled / scale}")
    print(f"Beta:                   {beta}")
    print(f"Expected average score: {exact_p1_objective(problem, start):.4f} -> {result.fun:.4f}")
    print(f"Function evaluations:   {result.nfev}")
    print(f"Time:                   {seconds:.2f} s, plus {grid_seconds:.2f} s for the start")
    print(f"Converged:              {result.success} ({result.message})")
    save_result("cobyla", {
        "optimizer": "COBYLA", "depth": 1, "gamma_scaled": gamma_scaled,
        "gamma": gamma_scaled / scale, "beta": beta, "starting_angles": start.tolist(),
        "expected_objective": float(result.fun), "function_evaluations": int(result.nfev),
        "seconds": seconds, "starting_point_seconds": grid_seconds,
        "converged": bool(result.success), "message": str(result.message)})


if __name__ == "__main__":
    main()
