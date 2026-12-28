"""COBYLA optimization of the QAOA angles. The evaluator decides where it runs."""

import time

import numpy as np
from scipy.optimize import minimize


def optimize(evaluate, theta0, settings, scale, execution_type, save_rows):
    """Minimize evaluate(theta) -> {"expected_objective": ..., ...} with COBYLA.

    Every evaluation is saved immediately. Returns the row with the lowest
    measured value. On noisy hardware that value is biased low, because the
    luckiest evaluation is selected.
    """
    rows = []
    evaluation_seconds = 0.0
    p = len(theta0) // 2

    def objective(theta):
        nonlocal evaluation_seconds
        if len(rows) >= settings.max_evaluations:
            raise RuntimeError("Evaluation budget reached")
        start = time.perf_counter()
        outcome = evaluate(theta, len(rows) + 1)
        elapsed = time.perf_counter() - start
        evaluation_seconds += elapsed
        row = {"execution_type": execution_type, "evaluation": len(rows) + 1}
        for layer in range(p):
            row[f"gamma_{layer + 1}"] = theta[layer] / scale
            row[f"gamma_scaled_{layer + 1}"] = theta[layer]
            row[f"beta_{layer + 1}"] = theta[p + layer]
        rows.append(row | outcome | {"evaluation_wall_seconds": elapsed})
        save_rows(rows)
        print(f"  evaluation {len(rows)}: expected objective "
              f"{outcome['expected_objective']:.3f}", flush=True)
        return outcome["expected_objective"]

    start = time.perf_counter()
    result = minimize(objective, theta0, method="COBYLA", tol=settings.tol,
                      options={"rhobeg": settings.rhobeg, "maxiter": settings.max_evaluations})
    total = time.perf_counter() - start
    best = min(rows, key=lambda row: row["expected_objective"])
    theta = np.array([best[f"gamma_scaled_{l + 1}"] for l in range(p)]
                     + [best[f"beta_{l + 1}"] for l in range(p)])
    return theta, best, {
        "objective_evaluations": len(rows),
        "optimizer_success": bool(result.success),
        "optimizer_status": int(result.status),
        "optimizer_message": str(result.message),
        "optimization_wall_seconds": total,
        "classical_optimizer_seconds": total - evaluation_seconds,
    }
