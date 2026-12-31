"""Shared by every Experiment 2 script: 30 new stocks, select exactly 18.

Experiment 1 (25 stocks, select 15) is everything outside this folder. Its solver code
is imported where possible, so both experiments use the same methods. No Experiment 1
file or result is read as data or changed.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
ROOT = FOLDER.parent
sys.path[:0] = [str(ROOT / "ibm-qaoa"), str(ROOT / "classical-simulated-annealing")]

from portfolio_problem import PortfolioProblem

NUM_STOCKS = 30
STOCKS_TO_SELECT = 18
PRICES_PATH = FOLDER / "experiment2_stock_prices.csv"
QUBO_PATH = FOLDER / "experiment2_qubo.npz"
RESULTS = FOLDER / "results"
CLASSICAL_SEEDS = range(1, 11)     # same seeds as Experiment 1


def load_problem():
    if not QUBO_PATH.exists():
        raise SystemExit("No QUBO yet. Run: python experiment2/experiment2_1_create_qubo.py")
    with np.load(QUBO_PATH) as saved:
        problem = PortfolioProblem(saved["Q"], int(saved["k"]), float(saved["penalty"]),
                                   [str(ticker) for ticker in saved["tickers"]])
    assert (problem.n, problem.k) == (NUM_STOCKS, STOCKS_TO_SELECT)
    return problem


def read_result(name):
    path = RESULTS / f"experiment2_{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_result(name, data):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"experiment2_{name}.json"
    data = {"experiment": 2, "finished_at": datetime.now().isoformat(timespec="seconds"),
            "num_stocks": NUM_STOCKS, "num_selected": STOCKS_TO_SELECT} | data
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {path}")


def optimal_objective():
    """The proven optimum, or None if brute force has not been run yet."""
    saved = read_result("brute_force")
    return saved["best_objective"] if saved else None


def stock_names(problem, x):
    return " ".join(np.array(problem.tickers)[np.asarray(x) == 1])


def run_classical(name, title, solve):
    """Time solve(problem, seed) -> portfolio for every seed, then print and save."""
    problem = load_problem()
    optimum = optimal_objective()
    runs = []
    for seed in CLASSICAL_SEEDS:
        x, seconds = solve(problem, seed)
        if x.sum() != problem.k:
            raise RuntimeError(f"Expected {problem.k} stocks, got {x.sum():.0f}")
        energy = float(problem.qubo_energy(x))
        runs.append({"seed": seed, "best_energy": energy,
                     "best_objective": energy + problem.offset, "seconds": seconds,
                     "stocks": stock_names(problem, x)})
        gap = "" if optimum is None else f", difference {energy + problem.offset - optimum:.4f}"
        print(f"Seed {seed:>2}: best objective {energy + problem.offset:.4f}{gap}, "
              f"time {seconds:.3f} s", flush=True)

    table = pd.DataFrame(runs)
    best = table.loc[table["best_objective"].idxmin()]
    print(f"\n{title.upper()}, EXPERIMENT 2")
    print(f"Best objective:       {best['best_objective']:.4f} (energy {best['best_energy']:.4f})")
    if optimum is None:
        print("Actual optimum:       unknown until experiment2_3_brute_force.py has been run")
    else:
        hits = int((abs(table["best_objective"] - optimum) < 1e-6).sum())
        print(f"Actual optimum:       {optimum:.4f}")
        print(f"Runs finding optimum: {hits} / {len(table)}")
    print(f"Mean best objective:  {table['best_objective'].mean():.4f}")
    print(f"Mean time:            {table['seconds'].mean():.3f} s per run")
    print(f"Best portfolio:       {best['stocks']}")
    save_result(name, {"method": title, "runs": runs})
