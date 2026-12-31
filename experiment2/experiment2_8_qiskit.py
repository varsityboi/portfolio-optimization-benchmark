"""Experiment 2, step 8: p=1 QAOA with the COBYLA angles on local Qiskit Aer, 10 seeds.

Same seeds and shot counts as Experiment 1. Never contacts IBM.

A full simulation of 30 qubits needs about 16 GB of memory, so this uses Aer's matrix
product state (MPS) method, which stores the same state in compressed form. The stocks
interact one after the other, which keeps that form small. It is the same QAOA circuit,
apart from the order of gates that can be swapped freely. The parts of the state that are
dropped are negligible (see CUTOFF). Simulation times are therefore not comparable with
Experiment 1, which used the full simulation.
"""

import time

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import Collect2qBlocks, ConsolidateBlocks
from qiskit_aer import AerSimulator

from experiment2_common import load_problem, read_result, save_result
from final_measurement import counts_table, summarize_counts
from qaoa_circuit import exact_p1_objective, ising_scale
from qubo_to_ising import qubo_to_ising

SHOT_COUNTS = [4096, 10000, 15000, 20000, 30000, 50000]
SEEDS = range(42, 52)
CUTOFF = 1e-12        # largest part of the state dropped after each gate
MAX_BOND = 256        # limits the memory; the state must stay below this


def build_circuit(problem, gamma_scaled, beta):
    """p=1 QAOA. Returns the circuit and the qubit that holds each stock at the end."""
    _, h, J = qubo_to_ising(problem.Q)
    gamma = gamma_scaled / ising_scale(h, J)
    J, n = J + J.T, problem.n
    circuit = QuantumCircuit(n)
    circuit.h(range(n))
    stock_at = list(range(n))
    for step in range(n - 1):            # the first stock moves past all the others
        for a in range(n - 1 - step):
            circuit.rzz(2 * gamma * J[stock_at[a], stock_at[a + 1]], a, a + 1)
            circuit.swap(a, a + 1)
            stock_at[a], stock_at[a + 1] = stock_at[a + 1], stock_at[a]
    for qubit in range(n):
        circuit.rz(2 * gamma * h[stock_at[qubit]], qubit)
        circuit.rx(2 * beta, qubit)
    return circuit, [stock_at.index(stock) for stock in range(n)]


def make_simulator():
    # Aer refuses the circuit because of a worst-case memory estimate, which
    # max_memory_mb overrides. MAX_BOND keeps the real memory use small.
    return AerSimulator(method="matrix_product_state", max_memory_mb=4_000_000,
                        matrix_product_state_truncation_threshold=CUTOFF,
                        matrix_product_state_max_bond_dimension=MAX_BOND,
                        mps_sample_measure_algorithm="mps_probabilities")


def merge_gates(circuit):
    """Combine the gates on each pair of qubits into one. The result is the same."""
    return PassManager([Collect2qBlocks(),
                        ConsolidateBlocks(force_consolidate=True)]).run(circuit)


def chance_of(simulator, circuit, qubit_of, x):
    """Noiseless chance that one shot measures portfolio x, and the largest bond."""
    circuit = merge_gates(circuit)
    circuit.save_amplitudes([sum(int(bit) << qubit for bit, qubit in zip(x, qubit_of))])
    circuit.save_matrix_product_state()
    data = simulator.run(circuit).result().data(0)
    bond = max(len(values) for values in data["matrix_product_state"][1])
    return float(abs(np.asarray(data["amplitudes"])[0]) ** 2), bond


def main():
    problem = load_problem()
    angles, reference = read_result("cobyla"), read_result("brute_force")
    if not angles:
        raise SystemExit("No angles yet. Run: python experiment2/experiment2_7_cobyla.py")
    if not reference:
        raise SystemExit("No optimum yet. Run: python experiment2/experiment2_3_brute_force.py")
    theta = [angles["gamma_scaled"], angles["beta"]]
    optimum = reference["best_objective"]
    expected = exact_p1_objective(problem, theta)

    circuit, qubit_of = build_circuit(problem, *theta)
    simulator = make_simulator()
    chance, bond = chance_of(simulator, circuit, qubit_of, reference["best_x"])
    if bond >= MAX_BOND:
        raise SystemExit("The compressed state reached its size limit, so it is not accurate")
    measured = QuantumCircuit(problem.n, problem.n)
    measured.compose(circuit, inplace=True)
    for stock, qubit in enumerate(qubit_of):
        measured.measure(qubit, stock)
    measured = merge_gates(measured)
    print(f"COBYLA angles: gamma {theta[0]:.6f} (scaled), beta {theta[1]:.6f}")
    print(f"Actual optimum: objective {optimum:.4f}\n", flush=True)

    runs = []
    for shots in SHOT_COUNTS:
        for seed in SEEDS:
            start = time.perf_counter()
            result = simulator.run(measured, shots=shots, seed_simulator=seed).result()
            counts = result.get_counts()
            seconds = time.perf_counter() - start
            summary = summarize_counts(
                counts_table(counts, problem, "qiskit_aer_mps_noiseless"), problem)
            if not summary["feasible_found"]:
                raise SystemExit(f"Seed {seed}: no portfolio of exactly 18 stocks was measured")
            objective = float(summary["best_feasible_objective"])
            runs.append({
                "shots": shots, "seed": seed, "best_objective": objective,
                "best_energy": float(summary["best_feasible_energy"]),
                "difference": objective - optimum,
                "found_optimum": bool(abs(objective - optimum) < 1e-6),
                "valid_percent": 100 * float(summary["feasible_probability"]),
                "mean_objective": float(summary["mean_measured_objective"]),
                "seconds": seconds, "stocks": summary["best_feasible_stocks"]})
            note = "  <-- OPTIMUM FOUND" if runs[-1]["found_optimum"] else ""
            print(f"{shots:>5} shots, seed {seed}: best {objective:.4f}, difference "
                  f"{objective - optimum:.4f}, valid {runs[-1]['valid_percent']:.1f}%, "
                  f"{seconds:.1f} s{note}", flush=True)

    print(f"\nQAOA p=1 WITH COBYLA ANGLES, EXPERIMENT 2 (optimum {optimum:.4f})")
    print(f"{'Shots':>6} {'Mean':>8} {'Std dev':>8} {'Best':>8} {'Worst':>8} {'Valid':>7} "
          f"{'Time':>8} {'Optimum':>8}")
    for shots in SHOT_COUNTS:
        group = [run for run in runs if run["shots"] == shots]
        best = np.array([run["best_objective"] for run in group])
        print(f"{shots:>6} {best.mean():>8.4f} {best.std(ddof=1):>8.4f} {best.min():>8.4f} "
              f"{best.max():>8.4f} {np.mean([r['valid_percent'] for r in group]):>6.2f}% "
              f"{np.mean([r['seconds'] for r in group]):>6.2f} s "
              f"{sum(r['found_optimum'] for r in group):>5}/{len(group)}")
    average = np.mean([run["mean_objective"] for run in runs if run["shots"] == SHOT_COUNTS[-1]])
    print(f"\nAverage score of all shots: {average:.2f} (theory: {expected:.2f})")
    print(f"Chance per shot of the optimum: 1 in {1 / chance:,.0f}")
    print(f"Chance that {SHOT_COUNTS[-1]:,} shots find it: "
          f"{100 * (1 - (1 - chance) ** SHOT_COUNTS[-1]):.3f}%")
    save_result("qiskit", {
        "method": "QAOA p=1, COBYLA angles, Qiskit Aer MPS (noiseless)", "depth": 1,
        "gamma_scaled": theta[0], "beta": theta[1], "optimal_objective": optimum,
        "expected_objective": expected, "chance_of_optimum_per_shot": chance,
        "largest_bond": bond, "cutoff": CUTOFF, "runs": runs})


if __name__ == "__main__":
    main()
