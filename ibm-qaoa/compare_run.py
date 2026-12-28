"""Compare one saved QAOA run with classical and simulated results on the SAME problem.

    python ibm-qaoa/compare_run.py hardware_YYYYMMDD_HHMMSS

Runs brute force and simulated annealing locally, then recalculates every angle
the run used, both noiselessly and on a local noisy simulator (needs qiskit-aer).
Submits no IBM jobs; it only reads the backend's current calibration.
"""

import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd

import config as cfg
import ibm_execution as ibm
from final_measurement import counts_table, summarize_counts
from portfolio_problem import all_objectives, exact_reference, load_problem
from qaoa_circuit import exact_p1_objective, exact_probabilities
from results_analysis import gaps
from run_experiment import prepare


def brute_force(problem):
    """Same search as classical-simulated-annealing/brute_force.py."""
    start = time.perf_counter()
    best_energy, best = float("inf"), None
    for combination in combinations(range(problem.n), problem.k):
        x = np.zeros(problem.n)
        x[list(combination)] = 1
        energy = x @ problem.Q @ x
        if energy < best_energy:
            best_energy, best = energy, x
    return best, time.perf_counter() - start


def simulated_annealing(problem, seed, iterations=100_000, t_start=10, t_end=0.01):
    """Same algorithm and settings as sa_multiple_runs.py."""
    rng = np.random.default_rng(seed)
    x = np.zeros(problem.n)
    x[rng.choice(problem.n, size=problem.k, replace=False)] = 1
    energy = x @ problem.Q @ x
    best, best_energy = x.copy(), energy
    start = time.perf_counter()
    for i in range(iterations):
        temperature = t_start * (t_end / t_start) ** (i / iterations)
        new = x.copy()
        new[rng.choice(np.where(x == 1)[0])] = 0
        new[rng.choice(np.where(x == 0)[0])] = 1
        new_energy = new @ problem.Q @ new
        delta = new_energy - energy
        if delta < 0 or rng.random() < np.exp(-delta / temperature):
            x, energy = new, new_energy
        if energy < best_energy:
            best, best_energy = x.copy(), energy
    return best, time.perf_counter() - start


def main(run_id):
    summary = pd.read_csv(cfg.RESULTS_DIR / f"qaoa_{run_id}_summary.csv").iloc[0]
    evaluations = pd.read_csv(cfg.RESULTS_DIR / f"qaoa_{run_id}_evaluations.csv")
    if summary["depth"] != 1:
        raise SystemExit("Only depth-1 runs are supported")
    problem = load_problem(int(summary["num_stocks"]))
    objectives = all_objectives(problem)
    reference = exact_reference(problem, objectives)
    optimum = "x" + "".join(str(int(bit)) for bit in reference.best_x)
    shots = int(summary["final_shots"])
    rows = []

    def add(method, execution_type, best_objective, **extra):
        rows.append({"method": method, "execution_type": execution_type,
                     "num_stocks": problem.n, "num_selected": problem.k,
                     "best_objective": best_objective,
                     **gaps(best_objective, reference), **extra})

    x, seconds = brute_force(problem)
    add("Brute force", "local_cpu", problem.objective(x), runtime_seconds=seconds)
    runs = [simulated_annealing(problem, seed) for seed in range(1, 11)]
    values = [problem.objective(x) for x, _ in runs]
    add("Simulated annealing (10 runs)", "local_cpu", min(values),
        runtime_seconds=np.mean([s for _, s in runs]),
        runs_reaching_optimum=int(np.sum(np.isclose(values, reference.best, atol=1e-8))))

    def add_qaoa(method, execution_type, table, **extra):
        stats = summarize_counts(table, problem)
        add(method, execution_type, stats.get("best_feasible_objective", np.nan),
            feasible_probability=stats["feasible_probability"],
            mean_objective=stats["mean_measured_objective"],
            optimum_probability=table.loc[table["portfolio"] == optimum, "probability"].sum(),
            **extra)

    probabilities = exact_probabilities(
        problem, [summary["gamma_scaled_1"], summary["beta_1"]], objectives).astype(float)
    feasible = np.array([bin(i).count("1") == problem.k for i in range(len(objectives))])
    index = int(reference.best_x @ (1 << np.arange(problem.n)))

    def add_exact(method, execution_type, p):
        """Exact expected values; the best portfolio is what `shots` typically finds."""
        order = np.flatnonzero(feasible)[np.argsort(objectives[feasible])]
        found = 1 - (1 - np.cumsum(p[order])) ** shots
        best = problem.objective(
            (int(order[np.searchsorted(found, 0.5)]) >> np.arange(problem.n)) & 1)
        add(method, execution_type, best, feasible_probability=p[feasible].sum(),
            mean_objective=p @ objectives, optimum_probability=p[index])

    add_exact("Random guessing (exact)", "theory", np.full(len(objectives), 1 / len(objectives)))
    add_exact("QAOA noiseless (exact)", "local_simulator_noiseless",
              probabilities / probabilities.sum())

    evaluations["noiseless_objective"] = [
        exact_p1_objective(problem, theta)
        for theta in evaluations[["gamma_scaled_1", "beta_1"]].to_numpy()]

    try:
        from qiskit_aer import AerSimulator
    except ImportError:
        print("qiskit-aer is not installed: skipping the noisy simulation")
    else:
        settings = cfg.Config(num_stocks=problem.n)
        if isinstance(summary.get("backend"), str):
            settings.backend = summary["backend"]
        backend = ibm.get_backend(ibm.connect(), settings.backend)
        prepared = prepare(settings, backend, problem)
        noisy = AerSimulator.from_backend(backend, method="density_matrix")

        # One simulator call for every evaluation, then the final angles.
        angles = [*evaluations[["gamma_scaled_1", "beta_1"]].to_numpy(),
                  [summary["gamma_scaled_1"], summary["beta_1"]]]
        circuits = [prepared["qaoa"].bind(theta, prepared["measured"]) for theta in angles]
        result = noisy.run(circuits, shots=shots, seed_simulator=cfg.Config.seed).result()
        tables = [counts_table(result.get_counts(i), problem, "local_simulator_noisy")
                  for i in range(len(circuits))]
        evaluations["noisy_simulator_objective"] = [
            summarize_counts(t, problem)["mean_measured_objective"] for t in tables[:-1]]
        add_qaoa("QAOA noisy simulator", "local_simulator_noisy", tables[-1])

    measured = pd.read_csv(cfg.RESULTS_DIR / f"qaoa_{run_id}_counts.csv")
    add_qaoa(f"QAOA run {run_id}", summary["execution_type"], measured,
             runtime_seconds=summary["runtime_seconds"],
             qpu_seconds=summary.get("qpu_seconds"))

    table = pd.DataFrame(rows)
    table.to_csv(cfg.RESULTS_DIR / f"comparison_{run_id}.csv", index=False)
    evaluations.to_csv(cfg.RESULTS_DIR / f"comparison_{run_id}_evaluations.csv", index=False)
    print(table.drop(columns=["num_stocks", "num_selected", "execution_type"])
          .to_string(index=False))
    columns = [c for c in ("evaluation", "expected_objective", "standard_error",
                           "noiseless_objective", "noisy_simulator_objective")
               if c in evaluations]
    print("\n" + evaluations[columns].to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
