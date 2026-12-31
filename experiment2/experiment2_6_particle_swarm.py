"""Experiment 2, step 6: particle swarm, 10 runs.

Uses the Experiment 1 algorithm and settings directly from
classical-simulated-annealing/particle_swarm.py.
"""

import time

from experiment2_common import run_classical
from particle_swarm import particle_swarm


def solve(problem, seed):
    start = time.perf_counter()
    x = particle_swarm(problem.Q, problem.k, seed)
    return x, time.perf_counter() - start


if __name__ == "__main__":
    run_classical("particle_swarm", "Particle swarm", solve)
