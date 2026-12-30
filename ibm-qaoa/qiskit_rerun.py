"""Compare the angles from five optimizers on the 25-stock QAOA circuit (local Qiskit Aer).

Runs 10 seeds per shot count with each optimizer's saved angles, without optimizing them
again. Experiments that are already saved are not run again. Never contacts IBM.
Results are added to results/qiskit_rerun_summary.json; existing data is kept.
The tables in section 7 of results.txt are updated at the end.
"""

import json
import os
import time
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
from qiskit import transpile
from qiskit_aer import AerSimulator

import config as cfg
from final_measurement import counts_table, summarize_counts
from portfolio_problem import exact_reference, load_problem
from qaoa_circuit import build_qaoa

SHOT_COUNTS = [4096, 10000, 15000, 20000, 30000, 50000]
SEEDS = range(42, 52)     # one run per seed, the same for every shot count
COMPILE_SEED = 42         # every run uses the same compiled circuit


def latest_angles(prefix, script):
    """The newest angles saved by this optimizer script."""
    files = sorted(cfg.RESULTS_DIR.glob(f"{prefix}_25_stocks_*.json"))
    if not files:
        raise SystemExit(f"No saved angles found. Run ibm-qaoa/{script} first")
    return json.loads(files[-1].read_text(encoding="utf-8"))


SAVED_ANGLES = {
    # COBYLA: the angles used in the IBM hardware run
    "COBYLA": pd.read_csv(cfg.RESULTS_DIR / "stage2_25_stocks" / "summary.csv").iloc[0],
    "Powell": latest_angles("powell", "powell_optimizer.py"),
    "DE": latest_angles("de", "de_optimizer.py"),
    "L-BFGS-B": latest_angles("lbfgsb", "lbfgsb_optimizer.py"),
    "Bayesian": latest_angles("bayesian", "bayesian_optimizer.py"),
}
ANGLES = {name: np.array([row["gamma_scaled"], row["beta"]], dtype=float)
          for name, row in SAVED_ANGLES.items()}

problem = load_problem(25)
assert (problem.n, problem.k) == (25, 15)

qaoa = build_qaoa(problem, 1, "standard")
for row in SAVED_ANGLES.values():          # same gamma units as the saved angles
    assert np.isclose(row["gamma_scaled"] / qaoa.scale, row["gamma"])
simulator = AerSimulator(method="statevector", precision="double")


def compile_circuit(theta):
    return transpile(qaoa.bind(theta, qaoa.with_measurements()),
                     basis_gates=["cx", "rz", "rx", "h"], optimization_level=1,
                     seed_transpiler=COMPILE_SEED)


path = cfg.RESULTS_DIR / "qiskit_rerun_summary.json"
saved_results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
experiments = saved_results.setdefault("multi_seed_experiments", [])


def find_experiment(shots, theta):
    """The latest saved experiment with these shots and angles, and the same seeds."""
    for e in reversed(experiments):
        if (e["shots"] == shots and [run["seed"] for run in e["runs"]] == list(SEEDS)
                and np.allclose([e["gamma_scaled"], e["beta"]], theta, rtol=1e-12)):
            return e
    return None


def save():
    """Write a temporary file first, so stopping midway cannot damage the results."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(saved_results, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


# Both objectives are x.T @ Q @ x + P * k**2, over portfolios of exactly 15 stocks.
reference = exact_reference(problem)
for name, theta in ANGLES.items():
    print(f"{name}: gamma {theta[0] / qaoa.scale} (scaled: {theta[0]}), beta {theta[1]}")
print(f"Actual optimum: energy {reference.best - problem.offset:.4f}, "
      f"objective {reference.best:.4f}", flush=True)


def run_experiment(name, circuit, shots):
    """Run every seed with this many shots, printing each run as it finishes."""
    runs = []
    for number, seed in enumerate(SEEDS, 1):
        start = time.perf_counter()
        counts = simulator.run(circuit, shots=shots, seed_simulator=seed).result().get_counts()
        seconds = time.perf_counter() - start

        measured = summarize_counts(counts_table(counts, problem, "qiskit_aer_noiseless"),
                                    problem)
        if not measured["feasible_found"]:
            raise SystemExit(f"Seed {seed}: no portfolio with exactly 15 stocks was measured")
        objective = float(measured["best_feasible_objective"])
        run = {
            "shots": shots,
            "seed": seed,
            "best_feasible_energy": float(measured["best_feasible_energy"]),
            "best_feasible_objective": objective,
            "difference": objective - reference.best,
            "feasible_shots": round(measured["feasible_probability"] * shots),
            "feasible_percent": 100 * float(measured["feasible_probability"]),
            "simulation_seconds": seconds,
            "best_feasible_stocks": measured["best_feasible_stocks"],
        }
        runs.append(run)
        print(f"\n{name} angles, {shots} shots, run {number}/{len(SEEDS)}")
        print(f"  Random seed:             {seed}")
        print(f"  Best feasible energy:    {run['best_feasible_energy']:.4f}")
        print(f"  Best feasible objective: {objective:.4f}")
        print(f"  Difference from optimum: {run['difference']:.4f}")
        print(f"  Feasible shots:          {run['feasible_shots']} / {shots} "
              f"({run['feasible_percent']:.1f}%)")
        print(f"  Simulation time:         {seconds:.2f} s", flush=True)
    return runs


def summarize_runs(runs):
    objectives, percents, seconds = (np.array([run[key] for run in runs]) for key in (
        "best_feasible_objective", "feasible_percent", "simulation_seconds"))
    return {
        "mean_best_objective": float(objectives.mean()),
        "std_best_objective": float(objectives.std(ddof=1)),   # sample standard deviation
        "min_best_objective": float(objectives.min()),
        "max_best_objective": float(objectives.max()),
        "mean_feasible_percent": float(percents.mean()),
        "mean_simulation_seconds": float(seconds.mean()),
    }


for name, theta in ANGLES.items():
    circuit = None
    for shots in SHOT_COUNTS:
        if find_experiment(shots, theta):
            print(f"{name} angles, {shots} shots: already saved, not run again", flush=True)
            continue
        if circuit is None:
            circuit = compile_circuit(theta)
        runs = run_experiment(name, circuit, shots)
        # Appended as a separate entry and saved at once; earlier experiments are kept.
        experiments.append({
            "finished_at": datetime.now().isoformat(timespec="seconds"), "optimizer": name,
            "num_stocks": problem.n, "num_selected": problem.k, "depth": 1, "shots": shots,
            "gamma": float(theta[0] / qaoa.scale), "gamma_scaled": float(theta[0]),
            "beta": float(theta[1]), "optimal_objective": reference.best,
            "runs": runs, "statistics": summarize_runs(runs),
        })
        save()


def compare_seeds(first_runs, second_runs, key):
    """Mean second - first difference over the seeds, and whether it could be chance.

    Runs are paired by seed. Differences under 2 standard errors may be chance.
    """
    change = np.array([b[key] - a[key] for a, b in zip(first_runs, second_runs)])
    error = change.std(ddof=1) / np.sqrt(len(change))
    clear = bool(abs(change.mean()) > 2 * error)
    return {"mean_difference": float(change.mean()), "standard_error": float(error),
            "clear_difference": clear}


comparison = []
for shots in SHOT_COUNTS:
    runs = {name: find_experiment(shots, theta)["runs"] for name, theta in ANGLES.items()}
    comparison.append({
        "shots": shots, **{name: summarize_runs(runs[name]) for name in ANGLES},
        "differences": {f"{b} minus {a}": {key: compare_seeds(runs[a], runs[b], key) for key in (
            "best_feasible_objective", "feasible_percent")} for a, b in combinations(ANGLES, 2)},
        "random_guessing_typical_best": reference.random_best(shots),
    })
saved_results["optimizer_comparison"] = comparison   # calculated from the experiments above
save()

print(f"\nCOMPARISON OF THE OPTIMIZED ANGLES (best feasible objective, optimum {reference.best:.4f})")
print(f"{'Shots':>6} {'Angles':>8} {'Mean':>8} {'Std dev':>8} {'Best':>8} {'Worst':>8} "
      f"{'Feasible':>9} {'Mean time':>10}")
for row in comparison:
    for name in ANGLES:
        stats = row[name]
        print(f"{row['shots']:>6} {name:>8} {stats['mean_best_objective']:>8.4f} "
              f"{stats['std_best_objective']:>8.4f} {stats['min_best_objective']:>8.4f} "
              f"{stats['max_best_objective']:>8.4f} {stats['mean_feasible_percent']:>8.2f}% "
              f"{stats['mean_simulation_seconds']:>8.2f} s")
print("\nDifference from COBYLA in mean best objective (negative = better than COBYLA)")
for row in comparison:
    parts = []
    for name in list(ANGLES)[1:]:
        change = row["differences"][f"{name} minus COBYLA"]["best_feasible_objective"]
        verdict = "clear" if change["clear_difference"] else "not clear"
        parts.append(f"{name} {change['mean_difference']:+.4f} ({verdict})")
    print(f"{row['shots']:>6} shots: {', '.join(parts)}")
print(f"\nSaved: {path}")


def results_tables():
    lines = []
    for name, theta in ANGLES.items():
        lines += [f"{name} angles (gamma {theta[0]:.6f} scaled, beta {theta[1]:.6f})",
                  " Shots     Mean  Std dev     Best    Worst  Valid shots     Time"]
        for row in comparison:
            stats = row[name]
            lines.append(
                f"{row['shots']:>6} {stats['mean_best_objective']:>8.4f} "
                f"{stats['std_best_objective']:>8.4f} {stats['min_best_objective']:>8.4f} "
                f"{stats['max_best_objective']:>8.4f} {stats['mean_feasible_percent']:>11.2f}% "
                f"{stats['mean_simulation_seconds']:>6.2f} s")
        lines.append("")
    others = list(ANGLES)[1:]
    lines += ["Difference from COBYLA in mean best objective, paired by seed (standard error).",
              "Negative = better than COBYLA. * = larger than 2 standard errors.",
              " Shots" + "".join(f"{name:>19}" for name in others)]
    for row in comparison:
        line = f"{row['shots']:>6}"
        for name in others:
            change = row["differences"][f"{name} minus COBYLA"]["best_feasible_objective"]
            star = "*" if change["clear_difference"] else " "
            value = f"{change['mean_difference']:+.4f} ({change['standard_error']:.4f}){star}"
            line += f"{value:>19}"
        lines.append(line.rstrip())
    lines += ["", "Mean best objective against random guessing (its typical best objective)",
              " Shots" + "".join(f"{name:>10}" for name in ANGLES) + "    Random"]
    for row in comparison:
        lines.append(f"{row['shots']:>6}" + "".join(
            f"{row[name]['mean_best_objective']:>10.4f}" for name in ANGLES)
            + f"{row['random_guessing_typical_best']:>10.4f}")
    return "\n".join(lines)


# Only the text between these two lines of results.txt is replaced.
FIRST, LAST = "--- tables written by qiskit_rerun.py ---", "--- end of tables ---"
text_path = cfg.PROJECT_ROOT / "results.txt"
text = text_path.read_text(encoding="utf-8") if text_path.exists() else ""
if text.count(FIRST) == text.count(LAST) == 1 and text.index(FIRST) < text.index(LAST):
    before, after = text.split(FIRST)[0], text.split(LAST)[1]
    text_path.write_text(f"{before}{FIRST}\n\n{results_tables()}\n\n{LAST}{after}",
                         encoding="utf-8", newline="\n")
    print(f"Updated section 7: {text_path}")
else:
    print(f"{text_path} was not updated: its table markers are missing")
