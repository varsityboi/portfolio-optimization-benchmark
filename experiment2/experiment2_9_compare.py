"""Experiment 2, step 9: compare all methods. Only reads saved results; runs nothing."""

import numpy as np

from experiment2_common import RESULTS, read_result


def main():
    names = ["brute_force", "simulated_annealing", "genetic_algorithm", "particle_swarm",
             "cobyla", "qiskit"]
    saved = {name: read_result(name) for name in names}
    if missing := [name for name in names if not saved[name]]:
        raise SystemExit(f"Not run yet: {', '.join(missing)}")
    brute, qiskit, cobyla = saved["brute_force"], saved["qiskit"], saved["cobyla"]
    optimum = brute["best_objective"]

    lines = ["EXPERIMENT 2: 30 STOCKS, SELECT 18", "",
             f"Actual optimum: objective {optimum:.4f} (energy {brute['best_energy']:.4f})",
             f"Best portfolio: {brute['stocks']}", "",
             f"{'Method':<24}{'Best':>9}{'Mean':>9}{'Difference':>12}{'Optimum':>10}{'Time per run':>15}",
             f"{'Brute force':<24}{optimum:>9.4f}{optimum:>9.4f}{0:>12.4f}{'proven':>10}"
             f"{brute['seconds']:>13.2f} s"]
    groups = [(saved[name]["method"], saved[name]["runs"]) for name in names[1:4]]
    for shots in sorted({run["shots"] for run in qiskit["runs"]}):
        groups.append((f"QAOA, {shots} shots",
                       [run for run in qiskit["runs"] if run["shots"] == shots]))
    for title, runs in groups:
        best = np.array([run["best_objective"] for run in runs])
        hits = int((abs(best - optimum) < 1e-6).sum())
        lines.append(f"{title:<24}{best.min():>9.4f}{best.mean():>9.4f}"
                     f"{best.min() - optimum:>12.4f}{f'{hits}/{len(runs)}':>10}"
                     f"{np.mean([run['seconds'] for run in runs]):>13.2f} s")
    chance = qiskit["chance_of_optimum_per_shot"]
    most = max(run["shots"] for run in qiskit["runs"])
    lines += ["", "Difference is the best run minus the optimum. QAOA times are simulation only.",
              f"COBYLA: gamma {cobyla['gamma_scaled']:.6f} (scaled), beta {cobyla['beta']:.6f}, "
              f"{cobyla['function_evaluations']} evaluations, {cobyla['seconds']:.2f} s",
              f"Chance per QAOA shot of measuring the optimum: 1 in {1 / chance:,.0f} "
              f"({100 * (1 - (1 - chance) ** most):.3f}% in {most} shots)"]
    text = "\n".join(lines) + "\n"
    print(text)
    path = RESULTS / "experiment2_summary.txt"
    path.write_text(text, encoding="utf-8")
    print("Saved:", path)


if __name__ == "__main__":
    main()
