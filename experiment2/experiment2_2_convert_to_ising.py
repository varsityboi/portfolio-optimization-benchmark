"""Experiment 2, step 2: convert the QUBO to the Ising form that QAOA uses, and check it."""

import numpy as np

from experiment2_common import FOLDER, load_problem
from qaoa_circuit import ising_scale
from qubo_to_ising import max_conversion_error, qubo_to_ising


def main():
    problem = load_problem()
    constant, h, J = qubo_to_ising(problem.Q)
    error = max_conversion_error(problem.Q)
    if error > 1e-7:
        raise SystemExit(f"The Ising conversion is wrong (largest difference {error:.1e})")
    path = FOLDER / "experiment2_ising.npz"
    np.savez(path, constant=constant, h=h, J=J)
    print(f"Qubits:             {problem.n}")
    print(f"Linear terms (h):   {len(h)}, from {h.min():.4f} to {h.max():.4f}")
    print(f"Pair terms (J):     {np.count_nonzero(J)}")
    print(f"Constant:           {constant:.4f}")
    print(f"Gamma scale:        {ising_scale(h, J):.4f}")
    print(f"Largest QUBO/Ising difference over 1,000 random portfolios: {error:.1e}")
    print("Saved:", path)


if __name__ == "__main__":
    main()
