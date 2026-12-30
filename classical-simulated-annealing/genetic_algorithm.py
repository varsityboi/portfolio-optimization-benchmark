"""Genetic Algorithm for the 25-stock QUBO problem (select exactly 15).

A population of portfolios evolves by selection, crossover and mutation. Every
step keeps exactly 15 stocks, so no invalid portfolio is ever evaluated.

Objective = x.T @ Q @ x + P * k**2, the same convention as the QAOA results.
It makes 10 runs of 100,000 portfolio evaluations each, the same number of
runs and iterations as sa_multiple_runs.py.

    python classical-simulated-annealing/genetic_algorithm.py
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

POPULATION_SIZE = 200
GENERATIONS = 500
TOURNAMENT_SIZE = 3
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.3
ELITE_COUNT = 2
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


def genetic_algorithm(Q, k, seed):
    rng = np.random.default_rng(seed)
    n = len(Q)
    rows = np.arange(POPULATION_SIZE)
    population = select_top_k(rng.random((POPULATION_SIZE, n)), k)   # random portfolios

    for generation in range(GENERATIONS):
        energies = energies_of(population, Q)
        if generation == GENERATIONS - 1:
            break

        # Selection: the best of a few random portfolios becomes a parent
        def pick_parents():
            entrants = rng.integers(POPULATION_SIZE, size=(POPULATION_SIZE, TOURNAMENT_SIZE))
            return population[entrants[rows, energies[entrants].argmin(axis=1)]]

        parents_a, parents_b = pick_parents(), pick_parents()

        # Crossover: keep the stocks both parents hold, then fill up to k at
        # random with stocks that only one parent holds
        children = select_top_k(parents_a + parents_b + rng.random((POPULATION_SIZE, n)), k)
        no_crossover = rng.random(POPULATION_SIZE) >= CROSSOVER_RATE
        children[no_crossover] = parents_a[no_crossover]

        # Mutation: swap one selected stock for an unselected one
        draws = rng.random((POPULATION_SIZE, n))
        remove = np.where(children == 1, draws, -1).argmax(axis=1)
        add = np.where(children == 0, draws, -1).argmax(axis=1)
        mutated = rows[rng.random(POPULATION_SIZE) < MUTATION_RATE]
        children[mutated, remove[mutated]] = 0
        children[mutated, add[mutated]] = 1

        # Elitism: the best portfolios survive unchanged, so the best is never lost
        children[:ELITE_COUNT] = population[np.argsort(energies)[:ELITE_COUNT]]
        population = children

    return population[energies.argmin()]


def main():
    problem = load_problem()
    optimum = OPTIMAL_ENERGY + problem.offset
    results = []

    for seed in SEEDS:
        start = time.perf_counter()
        best_x = genetic_algorithm(problem.Q, problem.k, seed)
        seconds = time.perf_counter() - start

        if best_x.sum() != problem.k:
            raise RuntimeError(f"Expected {problem.k} stocks, got {best_x.sum():.0f}")
        energy = float(problem.qubo_energy(best_x))
        objective = energy + problem.offset
        results.append({
            "algorithm": "Genetic Algorithm",
            "seed": seed,
            "num_stocks": problem.n,
            "stocks_to_select": problem.k,
            "best_energy": energy,
            "best_objective": objective,
            "difference_from_optimum": objective - optimum,
            "execution_time_seconds": seconds,
            "evaluations": POPULATION_SIZE * GENERATIONS,
            "selected_stocks": " ".join(np.array(problem.tickers)[best_x == 1]),
        })
        print(f"Seed {seed:>2}: best objective {objective:.4f}, "
              f"difference {objective - optimum:.4f}, time {seconds:.3f} s", flush=True)

    table = pd.DataFrame(results)
    best = table.loc[table["best_objective"].idxmin()]
    hits = int(np.isclose(table["best_energy"], OPTIMAL_ENERGY, rtol=0, atol=1e-8).sum())

    print("\nGENETIC ALGORITHM RESULTS")
    print(f"Best objective:         {best['best_objective']:.4f} (energy {best['best_energy']:.4f})")
    print(f"Actual optimum:         {optimum:.4f} (energy {OPTIMAL_ENERGY:.4f})")
    print(f"Difference:             {best['difference_from_optimum']:.4f}")
    print(f"Runs finding optimum:   {hits} / {len(table)}")
    print(f"Mean best objective:    {table['best_objective'].mean():.4f}")
    print(f"Mean execution time:    {table['execution_time_seconds'].mean():.3f} s per run")
    print(f"Total execution time:   {table['execution_time_seconds'].sum():.3f} s")
    print(f"Best portfolio:         {best['selected_stocks']}")

    output_path = ROOT / "results" / "genetic_algorithm_results.csv"
    table.to_csv(output_path, index=False)
    print("Saved to:", output_path)


if __name__ == "__main__":
    main()
