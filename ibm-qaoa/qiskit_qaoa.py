"""QAOA for the 25-stock portfolio problem, run on the local Qiskit simulator.

Same problem, angles and shots as our IBM hardware run. Never contacts IBM.
"""

import time
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

K = 15                         # stocks to select
SHOTS = 4096
GAMMA = 0.0021218952121321963  # angles used in the hardware run
BETA = -0.2174062429861415
BEST_ENERGY = -11164.457504984948  # true optimum, from brute force

Q = np.load(Path(__file__).resolve().parent.parent / "shared" / "Q.npy")
n = len(Q)

# QUBO -> Ising, using x = (1 - Z) / 2
J = np.triu(Q + Q.T, 1) / 4
h = -np.diag(Q) / 2 - J.sum(axis=0) - J.sum(axis=1)

# One-layer QAOA circuit
circuit = QuantumCircuit(n)
circuit.h(range(n))
for i in range(n):
    circuit.rz(2 * GAMMA * h[i], i)
    for j in range(i + 1, n):
        circuit.rzz(2 * GAMMA * J[i, j], i, j)
circuit.rx(2 * BETA, range(n))
circuit.measure_all()

simulator = AerSimulator(method="statevector")
circuit = transpile(circuit, simulator)

start = time.perf_counter()
counts = simulator.run(circuit, shots=SHOTS, seed_simulator=42).result().get_counts()
seconds = time.perf_counter() - start

# Best measured portfolio with exactly K stocks (Qiskit bitstrings are reversed)
valid_shots = 0
found = float("inf")
for bits, count in counts.items():
    x = np.array([int(b) for b in reversed(bits)])
    if x.sum() == K:
        valid_shots += count
        found = min(found, x @ Q @ x)

print(f"Time taken:       {seconds:.2f} s")
print(f"Valid shots:      {valid_shots} / {SHOTS}")
print(f"QAOA best energy: {found:.4f}")
print(f"Actual best:      {BEST_ENERGY:.4f}")
print(f"Difference:       {found - BEST_ENERGY:.4f}")
