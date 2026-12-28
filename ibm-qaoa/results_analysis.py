"""Optimality gaps, the random-sampling baseline and the benchmark comparison.

Gaps use the objective WITH the constant P * k**2. The raw QUBO energy is about
-11,164, so a relative gap on it would look close to zero for any portfolio.

    absolute_gap     = E - E_best
    relative_gap     = (E - E_best) / |E_best|
    normalized_gap   = (E - E_best) / (E_worst_feasible - E_best)

normalized_gap is 0 for the best 15-stock portfolio and 1 for the worst.
"""

import pandas as pd

import config as cfg


def gaps(objective, reference):
    absolute = objective - reference.best
    return {
        "absolute_gap": absolute,
        "relative_gap": absolute / abs(reference.best),
        "normalized_gap": absolute / (reference.worst_feasible - reference.best),
    }


def add_reference(summary, reference):
    """Compare a measurement summary with the exact optimum and random guessing."""
    summary |= {
        "optimal_objective": reference.best,
        "random_feasible_probability": reference.uniform_feasible_probability,
        "random_mean_objective": reference.uniform_mean,
        "random_median_best_objective": reference.random_best(summary["shots_measured"]),
    }
    if summary["feasible_found"]:
        summary |= gaps(summary["best_feasible_objective"], reference)
    return summary


def comparison_table(problem, reference):
    """Existing classical results next to every saved full-size QAOA run."""
    rows = []

    def add(algorithm, execution_type, energy, runtime, **extra):
        rows.append({"algorithm": algorithm, "execution_type": execution_type,
                     "num_stocks": problem.n, "num_selected": problem.k,
                     "best_energy": energy, "best_objective": energy + problem.offset,
                     **gaps(energy + problem.offset, reference),
                     "runtime_seconds": runtime, **extra})

    path = cfg.RESULTS_DIR / "brute_force_results.csv"
    if path.exists():
        row = pd.read_csv(path).iloc[0]
        add("Brute force", "local_cpu", row["best_energy"], row["execution_time_seconds"])
    path = cfg.SA_DIR / "sa_multiple_runs_results.csv"
    if path.exists():
        runs = pd.read_csv(path)
        add(f"Simulated annealing (best of {len(runs)}, mean time per run)", "local_cpu",
            runs["best_energy"].min(), runs["execution_time_seconds"].mean())
    for path in sorted(cfg.RESULTS_DIR.glob("qaoa_*_summary.csv")):
        row = pd.read_csv(path).iloc[0]
        if row["num_stocks"] != problem.n:
            continue
        extra = {key: row.get(key) for key in (
            "run_id", "backend", "depth", "feasible_probability", "qpu_seconds",
            "random_median_best_objective")}
        energy = row.get("best_feasible_energy", float("nan"))
        add("QAOA", row["execution_type"], energy, row["runtime_seconds"], **extra)
    return pd.DataFrame(rows)
