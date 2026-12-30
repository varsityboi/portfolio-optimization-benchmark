"""QAOA + COBYLA for the 25-stock portfolio problem (select 15).

COBYLA tunes gamma and beta by running the circuit on the local Qiskit
simulator, then the tuned circuit is measured once more. Never contacts IBM.
"""

import time
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

K = 15                             # stocks to select
SHOTS = 4096
MAX_EVALUATIONS = 40               # circuit runs COBYLA may use
START = [0.1, -0.1]                # untuned starting gamma (scaled) and beta
BEST_ENERGY = -11164.457504984948  # true optimum, from brute force

Q = np.load(Path(__file__).resolve().parent.parent / "shared" / "Q.npy")
n = len(Q)

# QUBO -> Ising, using x = (1 - Z) / 2
J = np.triu(Q + Q.T, 1) / 4
h = -np.diag(Q) / 2 - J.sum(axis=0) - J.sum(axis=1)
scale = max(np.abs(h).max(), np.abs(J).max())  # keeps gamma and beta similar in size
h, J = h / scale, J / scale

# One-layer QAOA circuit
gamma, beta = Parameter("gamma"), Parameter("beta")
circuit = QuantumCircuit(n)
circuit.h(range(n))
for i in range(n):
    circuit.rz(2 * gamma * h[i], i)
    for j in range(i + 1, n):
        circuit.rzz(2 * gamma * J[i, j], i, j)
circuit.rx(2 * beta, range(n))
circuit.measure_all()

simulator = AerSimulator(method="statevector")
circuit = transpile(circuit, simulator)


def run(angles, seed):
    """Run the circuit. Returns portfolios, their energies and their counts."""
    bound = circuit.assign_parameters({gamma: angles[0], beta: angles[1]})
    counts = simulator.run(bound, shots=SHOTS, seed_simulator=seed).result().get_counts()
    # Qiskit bitstrings are reversed: the last character is stock 0
    x = np.array([[int(b) for b in reversed(bits)] for bits in counts])
    return x, np.einsum("si,ij,sj->s", x, Q, x), np.array(list(counts.values()))


def average_energy(angles):
    """The value COBYLA minimizes: the average energy over all shots."""
    _, energies, counts = run(angles, seed=42)
    return np.average(energies, weights=counts)


start = time.perf_counter()
result = minimize(average_energy, START, method="COBYLA",
                  options={"rhobeg": 0.1, "maxiter": MAX_EVALUATIONS}, tol=1e-3)
x, energies, counts = run(result.x, seed=43)   # fresh shots with the tuned angles
seconds = time.perf_counter() - start

valid = x.sum(axis=1) == K
found = energies[valid].min()

print(f"Time taken:       {seconds:.2f} s")
print(f"Valid shots:      {counts[valid].sum()} / {SHOTS}")
print(f"QAOA best energy: {found:.4f}")
print(f"Actual best:      {BEST_ENERGY:.4f}")
print(f"Difference:       {found - BEST_ENERGY:.4f}")
