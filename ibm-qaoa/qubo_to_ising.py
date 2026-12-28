"""Convert the portfolio QUBO into an Ising Hamiltonian.

QUBO:         E(x) = x.T @ Q @ x,   x_i in {0, 1}
Substitution: x_i = (1 - Z_i) / 2
Ising:        H = C + sum(h_i * Z_i) + sum(J_ij * Z_i * Z_j),  i < j

Run this file directly to convert shared/Q.npy, validate and save the result.
"""

from pathlib import Path

import numpy as np
from qiskit.quantum_info import SparsePauliOp

Q_PATH = Path(__file__).resolve().parent.parent / "shared" / "Q.npy"
OUTPUT_PATH = Path(__file__).resolve().parent / "ising_coefficients.npz"


def qubo_to_ising(Q):
    """Return (constant, h, J), with J strictly upper triangular."""
    Q = np.asarray(Q, dtype=float)
    diagonal = np.diag(Q)

    # Both Q[i, j] and Q[j, i] contribute, so each pair is counted exactly once.
    J = np.triu(Q + Q.T, 1) / 4
    h = -diagonal / 2 - J.sum(axis=0) - J.sum(axis=1)
    constant = diagonal.sum() / 2 + J.sum()
    return float(constant), h, J


def ising_energy(constant, h, J, x):
    """Ising energy of a binary portfolio x (x_i = 0 means Z_i = +1)."""
    z = 1 - 2 * np.asarray(x, dtype=float)
    return constant + h @ z + z @ J @ z


def ising_operator(h, J, scale=1.0, wire_of=None):
    """Build H / scale, without the constant, as a SparsePauliOp.

    from_sparse_list takes explicit qubit indices, which avoids mistakes with
    Qiskit's reversed Pauli-string order. wire_of[i] is the qubit that holds
    stock i (default: qubit i).
    """
    n = len(h)
    wire_of = range(n) if wire_of is None else wire_of
    terms = [("Z", [wire_of[i]], h[i] / scale) for i in range(n)]
    terms += [("ZZ", [wire_of[i], wire_of[j]], J[i, j] / scale)
              for i in range(n) for j in range(i + 1, n)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n)


def max_conversion_error(Q, samples=1000, seed=42):
    """Largest |QUBO - Ising| energy difference over random portfolios."""
    constant, h, J = qubo_to_ising(Q)
    portfolios = np.random.default_rng(seed).integers(0, 2, size=(samples, len(h)))
    return max(abs(x @ Q @ x - ising_energy(constant, h, J, x)) for x in portfolios)


def main():
    Q = np.load(Q_PATH)
    constant, h, J = qubo_to_ising(Q)
    print("QUBO matrix shape:", Q.shape)
    print("Constant:", constant)
    print("\nLinear coefficients (h):")
    print(h)
    print("\nInteraction matrix (J):")
    print(J)

    np.savez(OUTPUT_PATH, h=h, J=J, constant=constant)
    print("\nIsing coefficients saved to:", OUTPUT_PATH)
    print("Largest QUBO/Ising difference over 1,000 random portfolios:",
          max_conversion_error(Q))


if __name__ == "__main__":
    main()
