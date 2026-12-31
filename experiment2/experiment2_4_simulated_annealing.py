"""Experiment 2, step 4: simulated annealing, 10 runs.

Same algorithm and settings as Experiment 1 (sa_multiple_runs.py).
"""

import time

import numpy as np

from experiment2_common import run_classical

INITIAL_TEMPERATURE = 10
FINAL_TEMPERATURE = 0.01
ITERATIONS = 100_000


def solve(problem, seed):
    Q, rng = problem.Q, np.random.default_rng(seed)
    x = np.zeros(problem.n)
    x[rng.choice(problem.n, size=problem.k, replace=False)] = 1
    energy = x @ Q @ x
    best_x, best_energy = x.copy(), energy

    start = time.perf_counter()
    for i in range(ITERATIONS):
        temperature = INITIAL_TEMPERATURE * (
            FINAL_TEMPERATURE / INITIAL_TEMPERATURE) ** (i / ITERATIONS)
        # Swap one selected stock for an unselected one
        new_x = x.copy()
        new_x[rng.choice(np.where(x == 1)[0])] = 0
        new_x[rng.choice(np.where(x == 0)[0])] = 1
        new_energy = new_x @ Q @ new_x
        delta = new_energy - energy
        if delta < 0 or rng.random() < np.exp(-delta / temperature):
            x, energy = new_x, new_energy
        if energy < best_energy:
            best_x, best_energy = x.copy(), energy
    return best_x, time.perf_counter() - start


if __name__ == "__main__":
    run_classical("simulated_annealing", "Simulated annealing", solve)
