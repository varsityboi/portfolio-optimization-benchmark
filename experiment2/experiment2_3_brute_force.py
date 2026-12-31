"""Experiment 2, step 3: brute force. Checks all 86,493,225 portfolios of 18 stocks.

Same one-at-a-time search as Experiment 1, so the two times can be compared. This is
about 26 times more portfolios than Experiment 1.
"""

import time
from itertools import combinations
from math import comb

import numpy as np

from experiment2_common import load_problem, save_result, stock_names


def main():
    problem = load_problem()
    Q, n, total = problem.Q, problem.n, comb(problem.n, problem.k)
    print(f"Checking {total:,} portfolios...", flush=True)
    best_energy, best = float("inf"), None

    start = time.perf_counter()
    for number, combination in enumerate(combinations(range(n), problem.k), 1):
        x = np.zeros(n)
        for index in combination:
            x[index] = 1
        energy = x.T @ Q @ x
        if energy < best_energy:
            best_energy, best = energy, combination
        if number % 5_000_000 == 0:
            elapsed = time.perf_counter() - start
            print(f"  {100 * number / total:5.1f}% done, {elapsed / 60:.1f} min, about "
                  f"{elapsed / number * (total - number) / 60:.1f} min left", flush=True)
    seconds = time.perf_counter() - start

    x = np.zeros(n)
    x[list(best)] = 1
    energy = float(problem.qubo_energy(x))
    print("\nBRUTE FORCE, EXPERIMENT 2")
    print(f"Actual optimum:  objective {energy + problem.offset:.4f} (energy {energy:.4f})")
    print(f"Best portfolio:  {stock_names(problem, x)}")
    print(f"Time:            {seconds:.2f} s")
    save_result("brute_force", {
        "method": "Brute force", "best_energy": energy,
        "best_objective": energy + problem.offset, "seconds": seconds,
        "portfolios_checked": total, "best_x": x.astype(int).tolist(),
        "stocks": stock_names(problem, x)})


if __name__ == "__main__":
    main()
