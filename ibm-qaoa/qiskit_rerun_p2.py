"""Compare the p=2 angles from four optimizers on the 25-stock QAOA circuit (local Qiskit Aer).

The p=2 version of qiskit_rerun.py: the same shot counts, seeds and simulator, but two
layers and the angles saved by p2_optimizers.py. It also calculates the exact chance that
a shot measures the optimum, for p=1 and p=2. Never contacts IBM.
Everything is saved in results/qiskit_rerun_p2_summary.json. Shot counts that are already
saved are not run again. The p=1 results are only read, never changed.
"""

import json
import os
import time
from datetime import datetime

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator

import config as cfg
from fast_simulator import FastSimulator
from final_measurement import counts_table, summarize_counts
from portfolio_problem import exact_reference, load_problem, selected_counts
from qaoa_circuit import build_qaoa

SHOT_COUNTS = [4096, 10000, 15000, 20000, 30000, 50000]
SEEDS = range(42, 52)     # one run per seed, same as p=1
COMPILE_SEED = 42
# DE is left out: its p=2 optimization was stopped before it finished.
METHODS = {"cobyla": "COBYLA", "powell": "Powell", "lbfgsb": "L-BFGS-B",
           "bayesian": "Bayesian"}
OUTPUT = cfg.RESULTS_DIR / "qiskit_rerun_p2_summary.json"


def load_angles():
    """The newest saved p=2 angles of every method: [gamma_1, gamma_2, beta_1, beta_2]."""
    angles = {}
    for key, name in METHODS.items():
        files = sorted(cfg.RESULTS_DIR.glob(f"p2_{key}_25_stocks_*.json"))
        if not files:
            raise SystemExit(f"No {name} angles. Run: python ibm-qaoa/p2_optimizers.py {key}")
        row = json.loads(files[-1].read_text(encoding="utf-8"))
        angles[name] = np.array(row["gammas_scaled"] + row["betas"], dtype=float)
    return angles


def load_p1_experiments():
    path = cfg.RESULTS_DIR / "qiskit_rerun_summary.json"
    if not path.exists():
        return {}
    saved = json.loads(path.read_text(encoding="utf-8"))["multi_seed_experiments"]
    return {(e.get("optimizer", "COBYLA"), e["shots"]): e for e in saved}


def save(data):
    """Write a temporary file first, so stopping midway cannot damage the results."""
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, OUTPUT)


def exact_chances(simulator, theta, reference):
    """Exact, noiseless chance per shot of a valid portfolio and of the optimum."""
    chance = simulator.probabilities(theta)
    problem = simulator.problem
    optimum = int(reference.best_x @ (1 << np.arange(problem.n)))
    total = chance.sum(dtype=float)
    valid = chance[selected_counts(problem.n) == problem.k].sum(dtype=float)
    return {"valid": float(valid / total), "optimum": float(chance[optimum] / total)}


def run_seeds(simulator, circuit, name, shots, problem, reference):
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
        difference = objective - reference.best
        percent = 100 * float(measured["feasible_probability"])
        runs.append({
            "seed": seed, "best_feasible_energy": float(measured["best_feasible_energy"]),
            "best_feasible_objective": objective, "difference": difference,
            "found_optimum": bool(abs(difference) < 1e-6), "feasible_percent": percent,
            "feasible_shots": round(percent * shots / 100), "simulation_seconds": seconds,
            "best_feasible_stocks": measured["best_feasible_stocks"],
        })
        note = "  <-- OPTIMUM FOUND" if runs[-1]["found_optimum"] else ""
        print(f"p=2 {name:>8}, {shots:>5} shots, run {number:>2}/{len(SEEDS)}, seed {seed}: "
              f"best {objective:.4f}, difference {difference:.4f}, "
              f"valid {percent:.1f}%, {seconds:.1f} s{note}", flush=True)
    return runs


def statistics(runs):
    best, valid, seconds = (np.array([run[key] for run in runs]) for key in (
        "best_feasible_objective", "feasible_percent", "simulation_seconds"))
    return {"mean": float(best.mean()), "std": float(best.std(ddof=1)),
            "best": float(best.min()), "worst": float(best.max()),
            "valid_percent": float(valid.mean()), "seconds": float(seconds.mean()),
            "found_optimum": sum(run["difference"] < 1e-6 for run in runs)}


def main():
    angles = load_angles()
    p1 = load_p1_experiments()
    problem = load_problem(25)
    assert (problem.n, problem.k) == (25, 15)
    reference = exact_reference(problem)
    data = json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else {}
    experiments = data.setdefault("experiments", [])
    for name, theta in angles.items():
        print(f"{name}: gammas (scaled) {theta[0]:.6f}, {theta[1]:.6f}, "
              f"betas {theta[2]:.6f}, {theta[3]:.6f}")
    print(f"Actual optimum: objective {reference.best:.4f}", flush=True)

    # Exact chances first; the simulator is then dropped to free its memory.
    exact = FastSimulator(problem)
    chances = {}
    for name, theta in angles.items():
        chances[name] = {"p2": exact_chances(exact, theta, reference)}
        if (name, SHOT_COUNTS[0]) in p1:
            row = p1[name, SHOT_COUNTS[0]]
            theta_p1 = np.array([row["gamma_scaled"], row["beta"]])
            chances[name]["p1"] = exact_chances(exact, theta_p1, reference)
    del exact
    data["exact_chance_per_shot"] = chances
    save(data)

    def find(name, shots):
        for e in reversed(experiments):
            if (e["optimizer"] == name and e["shots"] == shots
                    and [run["seed"] for run in e["runs"]] == list(SEEDS)
                    and np.allclose(e["gammas_scaled"] + e["betas"], angles[name], rtol=1e-12)):
                return e
        return None

    qaoa = build_qaoa(problem, 2, "standard")
    simulator = AerSimulator(method="statevector", precision="double")
    for name, theta in angles.items():
        circuit = transpile(qaoa.bind(theta, qaoa.with_measurements()),
                            basis_gates=["cx", "rz", "rx", "h"], optimization_level=1,
                            seed_transpiler=COMPILE_SEED)
        for shots in SHOT_COUNTS:
            if find(name, shots):
                print(f"p=2 {name}, {shots} shots: already saved, not run again", flush=True)
                continue
            runs = run_seeds(simulator, circuit, name, shots, problem, reference)
            experiments.append({
                "finished_at": datetime.now().isoformat(timespec="seconds"),
                "optimizer": name, "num_stocks": problem.n, "num_selected": problem.k,
                "depth": 2, "shots": shots, "gammas_scaled": theta[:2].tolist(),
                "gammas": (theta[:2] / qaoa.scale).tolist(), "betas": theta[2:].tolist(),
                "optimal_objective": reference.best, "runs": runs,
                "statistics": statistics(runs),
            })
            save(data)

    print(f"\nP=2 RESULTS (best objective over 10 seeds, optimum {reference.best:.4f})")
    print(f"{'Shots':>6} {'Angles':>8} {'Mean':>8} {'Std dev':>8} {'Best':>8} {'Worst':>8} "
          f"{'Valid':>7} {'Time':>8} {'Optimum':>8} {'p=1 mean':>9}")
    for shots in SHOT_COUNTS:
        for name in angles:
            s = statistics(find(name, shots)["runs"])
            old = p1.get((name, shots))
            before = f"{statistics(old['runs'])['mean']:.4f}" if old else "-"
            print(f"{shots:>6} {name:>8} {s['mean']:>8.4f} {s['std']:>8.4f} {s['best']:>8.4f} "
                  f"{s['worst']:>8.4f} {s['valid_percent']:>6.2f}% {s['seconds']:>6.2f} s "
                  f"{s['found_optimum']:>5}/{len(SEEDS)} {before:>9}")

    print("\nEXACT CHANCES PER SHOT (calculated, not sampled)")
    for name, row in chances.items():
        for depth, chance in sorted(row.items()):
            print(f"{name:>8} p={depth[1]}: valid {100 * chance['valid']:.2f}%, optimum 1 in "
                  f"{1 / chance['optimum']:,.0f} shots; chance that 50,000 shots find it: "
                  f"{100 * (1 - (1 - chance['optimum']) ** 50000):.2f}%")
    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
