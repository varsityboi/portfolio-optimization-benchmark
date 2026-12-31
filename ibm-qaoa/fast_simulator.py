"""Fast exact, noiseless expected objective of QAOA for any number of layers.

p=1 has a closed formula (exact_p1_objective), but deeper circuits do not, so this
simulates all 2**n portfolios. It gives the same result as exact_probabilities in
qaoa_circuit.py, only faster. Everything is calculated locally.
"""

import numpy as np

from portfolio_problem import all_objectives
from qaoa_circuit import ising_scale
from qubo_to_ising import qubo_to_ising


class FastSimulator:
    def __init__(self, problem):
        self.problem = problem
        self.n = problem.n
        _, h, J = qubo_to_ising(problem.Q)
        self.scale = ising_scale(h, J)            # gamma = gamma_scaled / scale
        self.objectives = all_objectives(problem)
        self.evaluations = 0

        # Energy = e_low + (one row of `cross` and one of e_high per selected high stock)
        n, Q = self.n, problem.Q
        self.low = low = n // 2
        a = ((np.arange(1 << low)[:, None] >> np.arange(low)) & 1).astype(float)
        self.e_low = np.einsum("ij,jk,ik->i", a, Q[:low, :low], a)
        self.cross = 2 * (a @ Q[:low, low:]).T
        self.state = np.empty(1 << n, dtype=np.complex64)
        self.buffer = np.empty_like(self.state)
        self.phase = np.empty((1 << (n - low), 1 << low), dtype=np.complex64)

    def _fill_phase(self, gamma):
        """exp(-i * gamma * energy) of every portfolio, doubled up one stock at a time."""
        Q, low = self.problem.Q, self.low
        phase = self.phase
        phase[0] = np.exp(-1j * gamma * self.e_low)
        for j in range(self.n - low):
            rows = np.arange(1 << j)
            pairs = 2 * (((rows[:, None] >> np.arange(j)) & 1) @ Q[low:low + j, low + j])
            of_row = np.exp(-1j * gamma * (pairs + Q[low + j, low + j])).astype(np.complex64)
            of_column = np.exp(-1j * gamma * self.cross[j]).astype(np.complex64)
            new = phase[1 << j:2 << j]
            np.multiply(phase[:1 << j], of_column, out=new)
            new *= of_row[:, None]

    def _mix(self, beta):
        """RX(2 * beta) on every qubit, up to five qubits per matrix product."""
        rx = np.array([[np.cos(beta), -1j * np.sin(beta)], [-1j * np.sin(beta), np.cos(beta)]])
        done = 0
        while done < self.n:
            size = min(5, self.n - done)
            matrix = np.ones((1, 1))
            for _ in range(size):
                matrix = np.kron(matrix, rx)
            matrix = matrix.astype(np.complex64)
            if done == 0:                              # rx is symmetric, so no transpose
                shape = (-1, 1 << size)
                np.matmul(self.state.reshape(shape), matrix, out=self.buffer.reshape(shape))
            else:
                shape = (-1, 1 << size, 1 << done)
                np.matmul(matrix, self.state.reshape(shape), out=self.buffer.reshape(shape))
            self.state, self.buffer = self.buffer, self.state
            done += size

    def _evolve(self, theta):
        """Leave the final QAOA state in self.state. theta = [gammas (scaled), betas]."""
        p = len(theta) // 2
        self.state.fill(2 ** (-self.n / 2))
        for gamma, beta in zip(theta[:p], theta[p:]):
            self._fill_phase(gamma / self.scale)
            self.state *= self.phase.ravel()
            self._mix(beta)
        self.evaluations += 1

    def probabilities(self, theta):
        """Probability of all 2**n portfolios."""
        self._evolve(theta)
        return self.state.real ** 2 + self.state.imag ** 2

    def expected_objective(self, theta):
        chance = self.probabilities(theta).reshape(self.phase.shape)
        objectives = self.objectives.reshape(self.phase.shape)
        # Add up short rows first, then in double precision
        weighted = np.einsum("ij,ij->i", chance, objectives).sum(dtype=float)
        return float(weighted / chance.sum(axis=1).sum(dtype=float))
