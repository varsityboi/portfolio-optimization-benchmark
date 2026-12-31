"""Experiment 2, step 5: genetic algorithm, 10 runs.

Uses the Experiment 1 algorithm and settings directly from
classical-simulated-annealing/genetic_algorithm.py.
"""

import time

from experiment2_common import run_classical
from genetic_algorithm import genetic_algorithm


def solve(problem, seed):
    start = time.perf_counter()
    x = genetic_algorithm(problem.Q, problem.k, seed)
    return x, time.perf_counter() - start


if __name__ == "__main__":
    run_classical("genetic_algorithm", "Genetic algorithm", solve)
