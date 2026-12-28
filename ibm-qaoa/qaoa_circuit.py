"""QAOA circuits, plus exact noiseless calculations of what they should produce.

The circuits use H / scale, where scale is the largest Ising coefficient. That
only changes the units of gamma (gamma = gamma_scaled / scale) and gives COBYLA
two parameters of similar size. Reported energies are never scaled.

Parameters are always ordered [gamma_1..gamma_p, beta_1..beta_p].
"""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import qaoa_ansatz

from qubo_to_ising import ising_operator, qubo_to_ising


@dataclass
class QAOACircuit:
    circuit: QuantumCircuit   # no measurements
    wire_of: list             # wire_of[i] = qubit that holds stock i at the end
    observable: object        # H without its constant, in original energy units
    constant: float           # add to <observable> to get the objective
    scale: float

    def bind(self, theta, circuit=None):
        """Bind [gammas, betas] by name, so parameter order cannot be confused."""
        circuit = self.circuit if circuit is None else circuit
        p = len(theta) // 2
        values = {f"γ[{l}]": theta[l] for l in range(p)}
        values |= {f"β[{l}]": theta[p + l] for l in range(p)}
        return circuit.assign_parameters({q: values[q.name] for q in circuit.parameters})

    def with_measurements(self):
        """Measure so that classical bit i is stock i."""
        n = self.circuit.num_qubits
        measured = QuantumCircuit(n, n)
        measured.compose(self.circuit, inplace=True)
        for stock, wire in enumerate(self.wire_of):
            measured.measure(wire, stock)
        return measured


def _swap_network(h, J, depth):
    """QAOA in which every pair of stocks meets once per layer on a line of qubits.

    exp(-i*gamma*J*ZZ) followed by SWAP costs 3 two-qubit gates, against 2 for
    the interaction alone, and removes the need for any other routing. It is the
    same unitary as Qiskit's QAOA ansatz, up to the final order of the stocks.
    """
    n = len(h)
    J = J + J.T
    gammas, betas = ParameterVector("γ", depth), ParameterVector("β", depth)
    circuit = QuantumCircuit(n)
    circuit.h(range(n))
    stock_at = list(range(n))
    for layer in range(depth):
        for step in range(n):
            last = layer == depth - 1 and step == n - 1  # no swap needed after this
            for a in range(step % 2, n - 1, 2):
                b = a + 1
                angle = 2 * gammas[layer] * J[stock_at[a], stock_at[b]]
                circuit.cx(a, b)
                circuit.rz(angle, b)
                if last:
                    circuit.cx(a, b)
                else:
                    # CX(a,b) then SWAP simplifies to CX(b,a) CX(a,b)
                    circuit.cx(b, a)
                    circuit.cx(a, b)
                    stock_at[a], stock_at[b] = stock_at[b], stock_at[a]
        for wire in range(n):
            circuit.rz(2 * gammas[layer] * h[stock_at[wire]], wire)
            circuit.rx(2 * betas[layer], wire)
    return circuit, [stock_at.index(stock) for stock in range(n)]


def build_qaoa(problem, depth=1, compilation="swap_network"):
    constant, h, J = qubo_to_ising(problem.Q)
    scale = ising_scale(h, J)
    if compilation == "standard":
        circuit = qaoa_ansatz(ising_operator(h, J, scale), reps=depth)
        wire_of = list(range(problem.n))
    else:
        circuit, wire_of = _swap_network(h / scale, J / scale, depth)
    return QAOACircuit(circuit, wire_of, ising_operator(h, J, wire_of=wire_of),
                       constant + problem.offset, scale)


def ising_scale(h, J):
    return float(max(np.abs(h).max(), np.abs(J).max()))


def _p1_terms(problem, gamma_scaled):
    """Coefficients (c0, c1, c2, c3) of the noiseless p=1 expected objective:

    c0 + c1 * sin(2*beta) + c2 * sin(4*beta) + c3 * sin(2*beta)**2
    """
    constant, h, J = qubo_to_ising(problem.Q)
    gamma = gamma_scaled / ising_scale(h, J)
    n = len(h)
    J = J + J.T
    cos_j = np.cos(2 * gamma * J)          # diagonal is cos(0) = 1
    c1 = h @ (np.sin(2 * gamma * h) * cos_j.prod(axis=1))
    c2 = c3 = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            others = np.ones(n, dtype=bool)
            others[[i, j]] = False
            one_y = (np.cos(2 * gamma * h[i]) * cos_j[i, others].prod()
                     + np.cos(2 * gamma * h[j]) * cos_j[j, others].prod())
            plus = (np.cos(2 * gamma * (h[i] + h[j]))
                    * np.cos(2 * gamma * (J[i] + J[j]))[others].prod())
            minus = (np.cos(2 * gamma * (h[i] - h[j]))
                     * np.cos(2 * gamma * (J[i] - J[j]))[others].prod())
            c2 += 0.5 * J[i, j] * np.sin(2 * gamma * J[i, j]) * one_y
            c3 -= 0.5 * J[i, j] * (plus - minus)
    return constant + problem.offset, c1, c2, c3


def _p1_value(terms, beta):
    c0, c1, c2, c3 = terms
    return c0 + c1 * np.sin(2 * beta) + c2 * np.sin(4 * beta) + c3 * np.sin(2 * beta) ** 2


def exact_p1_objective(problem, theta):
    """Closed-form noiseless expected objective for p=1 (no simulation needed)."""
    return float(_p1_value(_p1_terms(problem, theta[0]), theta[1]))


def noiseless_warm_start(problem, depth=1, gamma_max=1.0, points=200):
    """Starting angles from a grid search of the noiseless p=1 formula.

    This is a LOCAL calculation, not a hardware result. For depth > 1 the p=1
    angles are spread over a linear ramp, which is only a heuristic.
    """
    betas = np.linspace(-np.pi / 2, np.pi / 2, 361)
    best = (np.inf, 0.0, 0.0)
    for gamma in np.linspace(gamma_max / points, gamma_max, points):
        values = _p1_value(_p1_terms(problem, gamma), betas)
        if values.min() < best[0]:
            best = (values.min(), gamma, betas[values.argmin()])
    _, gamma, beta = best
    if depth == 1:
        return np.array([gamma, beta])
    ramp = (np.arange(depth) + 0.5) / depth
    return np.concatenate([gamma * ramp, beta * (1 - ramp)])


def exact_probabilities(problem, theta, objectives):
    """Noiseless probability of all 2**n portfolios (simulation, any depth)."""
    n = problem.n
    _, h, J = qubo_to_ising(problem.Q)
    scale = ising_scale(h, J)
    p = len(theta) // 2
    state = np.full(1 << n, 2 ** (-n / 2), dtype=np.complex64)
    chunk = 1 << 20
    for gamma, beta in zip(theta[:p], theta[p:]):
        # The constant inside `objectives` is only a global phase.
        for start in range(0, 1 << n, chunk):
            part = slice(start, start + chunk)
            state[part] *= np.exp(-1j * gamma / scale * objectives[part].astype(float))
        c, s = np.float32(np.cos(beta)), np.complex64(-1j * np.sin(beta))
        for qubit in range(n):
            view = state.reshape(-1, 2, 1 << qubit)
            zero = view[:, 0].copy()
            view[:, 0] = c * zero + s * view[:, 1]
            view[:, 1] = s * zero + c * view[:, 1]
    return state.real ** 2 + state.imag ** 2
