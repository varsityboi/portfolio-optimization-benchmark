"""Particle Swarm Optimisation for the 25-stock QUBO problem (select exactly 15).

Each particle holds one continuous score per stock, and its portfolio is the 15
highest-scoring stocks, so no invalid portfolio is ever evaluated.

Objective = x.T @ Q @ x + P * k**2, the same convention as the QAOA results.
It makes 10 runs of 100,000 portfolio evaluations each, the same number of
runs and iterations as sa_multiple_runs.py.

    python classical-simulated-annealing/particle_swarm.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ibm-qaoa"))
from portfolio_problem import load_problem

OPTIMAL_ENERGY = -11164.457504984948   # proven by brute_force.py

SWARM_SIZE = 200
ITERATIONS = 500
INERTIA = 0.729       # common textbook values
OWN_PULL = 1.49445
SWARM_PULL = 1.49445
MAX_VELOCITY = 0.5
SEEDS = range(1, 11)


def energies_of(portfolios, Q):
    """QUBO energy x.T @ Q @ x of every row."""
    return ((portfolios @ Q) * portfolios).sum(axis=1)


def select_top_k(scores, k):
    """Turn each row of scores into a portfolio of its k highest-scoring stocks."""
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    portfolios = np.zeros(scores.shape)
    np.put_along_axis(portfolios, top, 1.0, axis=1)
    return portfolios


def particle_swarm(Q, k, seed):
    rng = np.random.default_rng(seed)
    shape = (SWARM_SIZE, len(Q))
    positions = rng.random(shape)
    velocities = rng.uniform(-MAX_VELOCITY, MAX_VELOCITY, shape)
    own_best = positions.copy()                     # each particle's best position
    own_best_energy = np.full(SWARM_SIZE, np.inf)

    for iteration in range(ITERATIONS):
        energies = energies_of(select_top_k(positions, k), Q)

        improved = energies < own_best_energy
        own_best[improved] = positions[improved]
        own_best_energy[improved] = energies[improved]
        swarm_best = own_best[own_best_energy.argmin()]
        if iteration == ITERATIONS - 1:
            break

        # Pull every particle towards its own best and the swarm's best position
        velocities = (INERTIA * velocities
                      + OWN_PULL * rng.random(shape) * (own_best - positions)
                      + SWARM_PULL * rng.random(shape) * (swarm_best - positions))
        velocities = np.clip(velocities, -MAX_VELOCITY, MAX_VELOCITY)
        positions = positions + velocities

    return select_top_k(swarm_best[None, :], k)[0]


def main():
    problem = load_problem()
    optimum = OPTIMAL_ENERGY + problem.offset
    results = []

    for seed in SEEDS:
        start = time.perf_counter()
        best_x = particle_swarm(problem.Q, problem.k, seed)
        seconds = time.perf_counter() - start

        if best_x.sum() != problem.k:
            raise RuntimeError(f"Expected {problem.k} stocks, got {best_x.sum():.0f}")
        energy = float(problem.qubo_energy(best_x))
        objective = energy + problem.offset
        results.append({
            "algorithm": "Particle Swarm Optimisation",
            "seed": seed,
            "num_stocks": problem.n,
            "stocks_to_select": problem.k,
            "best_energy": energy,
            "best_objective": objective,
            "difference_from_optimum": objective - optimum,
            "execution_time_seconds": seconds,
            "evaluations": SWARM_SIZE * ITERATIONS,
            "selected_stocks": " ".join(np.array(problem.tickers)[best_x == 1]),
        })
        print(f"Seed {seed:>2}: best objective {objective:.4f}, "
              f"difference {objective - optimum:.4f}, time {seconds:.3f} s", flush=True)

    table = pd.DataFrame(results)
    best = table.loc[table["best_objective"].idxmin()]
    hits = int(np.isclose(table["best_energy"], OPTIMAL_ENERGY, rtol=0, atol=1e-8).sum())

    print("\nPARTICLE SWARM OPTIMISATION RESULTS")
    print(f"Best objective:         {best['best_objective']:.4f} (energy {best['best_energy']:.4f})")
    print(f"Actual optimum:         {optimum:.4f} (energy {OPTIMAL_ENERGY:.4f})")
    print(f"Difference:             {best['difference_from_optimum']:.4f}")
    print(f"Runs finding optimum:   {hits} / {len(table)}")
    print(f"Mean best objective:    {table['best_objective'].mean():.4f}")
    print(f"Mean execution time:    {table['execution_time_seconds'].mean():.3f} s per run")
    print(f"Total execution time:   {table['execution_time_seconds'].sum():.3f} s")
    print(f"Best portfolio:         {best['selected_stocks']}")

    output_path = ROOT / "results" / "particle_swarm_results.csv"
    table.to_csv(output_path, index=False)
    print("Saved to:", output_path)


if __name__ == "__main__":
    main()
